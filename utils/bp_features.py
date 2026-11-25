# MIT License
#
# Copyright (c) 2023 Rehman Ali
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
# Portions adapted from Rehman Ali, WaveformInversionUST (MIT).
# Copyright (c) 2023 Rehman Ali
# Source: https://github.com/rehmanali1994/WaveformInversionUST
# Complete upstream MIT notice is retained below.
# Local PyTorch/NumPy port and learned-reconstruction extensions; see README.md.
"""
Frozen-water-operator backprojection features for learned SoS reconstruction.

Physics done ONCE (per frequency): factorize H_water on the 481^2 grid (GPU
block-LU), solve the 64 source wavefields u0 and virtual sources VIRT in water.
Per slice, the only physics is one 64-RHS ADJOINT solve per frequency of the
data residual at the water model -> the backprojection image

    g_f = -sum_tx Re[ conj(sc_tx * VIRT_f_tx) * lambda_tx ]

which is exactly the first FWI gradient evaluated at water. Together with the
fast TOF map these are the U-Net input channels; the label is (band-limited)
GT SoS. Preprocessing (windowed DTFT, phase screen, acceptance angle, outlier
removal) mirrors run_fwi/MultiFrequencyWaveformInv3DPhantom.m exactly.
"""
import numpy as np
import scipy.io as sio
import torch

from pathlib import Path
from .helmholtz_gpu import HelmholtzGPU
from .helmholtz_fwi import ringing_removal

_env = __import__('os').environ.get
_DEFAULT_CAL = Path(__file__).resolve().parents[1] / 'data' / 'CalibrationPos_PURE_v2.mat'
CAL = Path(_env('RECON_CALIBRATION', str(_DEFAULT_CAL))).expanduser().resolve()
if not CAL.is_file():
    raise FileNotFoundError(
        f'Calibration file not found: {CAL}. Set RECON_CALIBRATION to its path.')


def _mhz(s):
    return np.array([float(v)*1e6 for v in s.split(',') if v.strip()])


# --- frequency plan -------------------------------------------------------
# BASE   frequencies actually present in the recorded band, backprojected directly.
#        Our raw -6 dB band is 0.82-1.56 MHz; 0.9/1.1/1.3 is its usable core.
#        (0.8 MHz was tested and REFUTED: 0/7 slices. Below ~0.7 there is no
#        signal at all -- which is what frequency differencing is for.)
# XFREQS the DTFT extraction grid. A superset of BASE: the extra lines exist only
#        to be differenced, and cost one DTFT each (no PDE solve).
# DIFFS  synthesised DIFFERENCE frequencies (MHz). Measured data obeys
#            phase(u(f1) conj(u(f2))) = phi(f1) - phi(f2) ~ 2*pi*(f1-f2)*t,
#        so the product IS data at f1-f2: same traveltime, wavelength (f1-f2)^-1
#        times longer. At df = 0.1 MHz that is 15 mm vs 1.15 mm at 1.3 MHz --
#        genuinely complementary smooth-structure information, which no
#        recombination of the in-band lines can provide.
#        Gate (test_freqdiff.py, on the twin): phase-vs-traveltime correlation
#        0.837 at df=0.1, 0.568 at 0.2, 0.568->-0.03 by 0.3 and -0.29 at 0.4 MHz.
#        NARROW pairs only -- wide pairs decorrelate.
#   USCT_FREQS=0.9,1.1,1.3  USCT_XFREQS=0.9,1.0,1.1,1.2,1.3  USCT_DIFF=0.1,0.2
BASE = _mhz(_env('USCT_FREQS', '0.9,1.1,1.3'))
XFREQS = _mhz(_env('USCT_XFREQS', '')) if _env('USCT_XFREQS') else BASE.copy()
DIFFS = _mhz(_env('USCT_DIFF', ''))
# Everything downstream (backprojection operators, channel indexing in
# ablate.bank_idx, USCT_SEL_FREQS) counts frequencies with THIS list.
FREQS = np.concatenate([BASE, DIFFS])
NBASE = len(BASE)
assert all(np.min(np.abs(XFREQS-f)) < 1.0 for f in BASE), \
    f'USCT_XFREQS {XFREQS/1e6} must contain every USCT_FREQS {BASE/1e6}'
_BSEL = [int(np.argmin(np.abs(XFREQS-f))) for f in BASE]     # BASE -> XFREQS column
# adjacent-pair decomposition of each difference frequency
_DPAIRS = [[(i, j) for i in range(len(XFREQS)) for j in range(len(XFREQS))
            if XFREQS[i] > XFREQS[j] and abs((XFREQS[i]-XFREQS[j]) - df) < 1e3]
           for df in DIFFS]
for _df, _p in zip(DIFFS, _DPAIRS):
    assert _p, f'no pair in USCT_XFREQS {XFREQS/1e6} MHz differs by {_df/1e6} MHz'
DX, XMAX = 0.5e-3, 120e-3
SRC_AMP = 1.0
FOV = 0.13                    # output-feature field of view
NPIX = 256                    # output-feature resolution
C_WATER = 1500.0
SIGN = -1

# k-Wave stores alpha_coeff in dB/(MHz^y cm).  HelmholtzSolver instead uses
# imaginary slowness in Np/(Hz m), named ``atten`` in that API.  At frequency f,
# alpha_np_per_m = alpha_coeff*(f/1MHz)^y*100/DB_PER_NP and the Helmholtz
# convention gives alpha_np_per_m = f*atten.  Keeping the tiny y=1.01 correction
# per frequency avoids silently treating the label as a solver-ready map.
ALPHA_POWER = 1.01
DB_PER_NP = 20.0/np.log(10.0)
SLOWNESS_TO_DB_MHZ_CM = DB_PER_NP*(1e6/1e2)
ATTEN_WATER_COEFF = 0.0002533


def kwave_alpha_to_helmholtz(alpha_coeff, freqs=FREQS,
                             alpha_power=ALPHA_POWER):
    """Convert float32 k-Wave alpha coefficients to ``(F,Ny,Nx)`` slowness.

    The return is float32 by contract; BandAssembler promotes it internally for
    stable operator assembly.  Negative or non-finite attenuation is rejected.
    """
    q = np.asarray(alpha_coeff)
    if q.dtype != np.float32 or q.ndim != 2:
        raise TypeError(f'alpha_coeff must be float32 (Ny,Nx), got {q.dtype} {q.shape}')
    if not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError('alpha_coeff must be finite and non-negative')
    fhz = np.asarray(freqs, dtype=np.float32)
    scale = (fhz/np.float32(1e6))**np.float32(alpha_power-1.0)
    scale = scale/np.float32(SLOWNESS_TO_DB_MHZ_CM)
    return (scale[:, None, None]*q[None]).astype(np.float32)

x = np.arange(-XMAX, XMAX + DX/2, DX); y = x.copy()
N = x.size                                                    # 481

_cal = sio.loadmat(CAL); _pos = _cal['pos_ele']
el = np.stack([_pos[:,0]-_pos[:,0].mean(), _pos[:,2]-_pos[:,2].mean()], 1)  # (256,2)=(a,b)
TXs = np.arange(0, 256, 4)                                    # 64 Tx
ix256 = np.array([np.argmin(np.abs(x-b)) for b in el[:,1]])
iy256 = np.array([np.argmin(np.abs(y-a)) for a in el[:,0]])

# Acceptance angle: exclude +-EXCL elements around each Tx.
# The collaborator's MultiFrequencyFreqDiffWaveformInv.m uses numElemLeftRightExcl = 31,
# i.e. 192 of 256 receivers per transmit; ours has always used 63, i.e. only 128 -- half
# the angular coverage per transmit, which is what a single-gradient backprojection needs
# most. USCT_EXCL makes it an ablation knob (default keeps the historical 63).
_EXCL = int(_env('USCT_EXCL', '63'))
elemInclude = np.ones((256, 256), bool)
for t in range(256):
    elemInclude[t, (np.arange(-_EXCL, _EXCL+1) + t) % 256] = False
inclTx = elemInclude[TXs]                                     # (64,256)

# geometric TOFs + phase screen for grid-snapped element positions
XXe, YYe = el[:,1], el[:,0]
geomTOFs = np.sqrt((XXe[:,None]-XXe[None,:])**2 + (YYe[:,None]-YYe[None,:])**2) / C_WATER
xd, yd = x[ix256], y[iy256]
geo_disc = np.sqrt((xd[:,None]-xd[None,:])**2 + (yd[:,None]-yd[None,:])**2) / C_WATER
geo_err = geo_disc - geomTOFs                                 # (256,256)


def _lowpass(img, k_cyc_per_m, order=8):
    """Smooth Butterworth low-pass (cycles/m) on the 481^2 grid. A SHARP cutoff
    rings at the cutoff frequency and buries the smooth imaging term — the
    Butterworth rolloff is what reveals the breast structure in B."""
    kx = np.fft.fftfreq(N, DX)
    KX, KY = np.meshgrid(kx, kx)
    filt = 1.0/(1.0 + (np.sqrt(KX**2 + KY**2)/k_cyc_per_m)**order)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * filt))


def physics_update_fields(contrib, scaled_virtual, spatial_shape, mask,
                          precond_eps=0.05, spectral_filter=None):
    """Turn adjoint fields into float32 pseudo-Hessian CNN inputs.

    Returns ``[descent update, log10 illumination, source coherence]`` per
    frequency. Inputs must be complex64; float16 is deliberately rejected.
    Dataset normalization is fitted later from TRAIN acquisitions only.
    """
    if contrib.dtype != torch.complex64 or scaled_virtual.dtype != torch.complex64:
        raise TypeError('physics update requires complex64 fields (float32 real data)')
    if contrib.shape != scaled_virtual.shape or contrib.ndim != 3:
        raise ValueError(f'expected matching (F,P,S) fields, got '
                         f'{tuple(contrib.shape)} and {tuple(scaled_virtual.shape)}')
    H, W = map(int, spatial_shape)
    if H*W != contrib.shape[1]:
        raise ValueError(f'spatial_shape {spatial_shape} does not match P={contrib.shape[1]}')
    m = torch.as_tensor(mask, device=contrib.device, dtype=torch.bool).reshape(-1)
    if m.numel() != H*W or not bool(m.any()):
        raise ValueError('mask must contain at least one pixel and match spatial_shape')
    if not (np.isfinite(precond_eps) and precond_eps > 0):
        raise ValueError('precond_eps must be finite and positive')

    B = contrib.sum(-1)
    illum = scaled_virtual.abs().square().sum(-1)
    ref = torch.quantile(illum[:, m], 0.95, dim=1)
    tiny = torch.finfo(torch.float32).tiny
    ref = ref.clamp_min(tiny)
    update = -B.real/(illum + float(precond_eps)*ref[:, None])
    coherence = (B.abs()/contrib.abs().sum(-1).clamp_min(tiny)).clamp_(0.0, 1.0)
    log_illum = torch.log10(illum.clamp_min(tiny))
    mf = m.to(torch.float32)[None]
    raw = torch.stack([update*mf, log_illum*mf, coherence*mf], 1)
    raw = raw.reshape(contrib.shape[0], 3, H, W)
    if spectral_filter is not None:
        filt = torch.as_tensor(spectral_filter, device=contrib.device,
                               dtype=torch.float32)
        if tuple(filt.shape) != (H, W):
            raise ValueError(f'spectral_filter must be {(H, W)}, got {tuple(filt.shape)}')
        q = raw.reshape(-1, H, W)
        raw = torch.fft.ifft2(torch.fft.fft2(q)*filt[None]).real.reshape_as(raw)
        raw = raw*mf.reshape(1, 1, H, W)
        raw[:, 2].clamp_(0.0, 1.0)
    raw = raw.to(torch.float32)
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError('non-finite pseudo-Hessian feature')
    return raw, {
        'illum_p95': ref.to(torch.float32),
        'coherence_mean': coherence[:, m].mean(1).to(torch.float32),
    }


def synth_diff(RECx):
    """Synthesise data at the DIFFS frequencies from RECx (64,256,len(XFREQS)).

    For each pair (f1,f2) with f1-f2 = df:  D = REC(f1) conj(REC(f2)) / |REC(f2)|.
    The division is not cosmetic -- the raw product decays like 1/r (two 1/sqrt(r)
    factors) whereas the 2D Green's function the backprojector simulates at df
    decays like 1/sqrt(r), so the raw product would present a sqrt(r) amplitude
    error to a solver that can only absorb ONE complex scalar per transmit.
    Keeping |REC(f1)| restores the right decay and leaves the phase untouched.

    Pairs sharing a df are averaged for SNR, but only after their global phase
    offset is removed: phi_src(f1)-phi_src(f2) is a per-pair constant (the source
    spectrum's phase), and averaging without aligning it cancels signal.
    Alignment is fitted on acceptance-angle traces only.

    Zeros propagate: an outlier-killed line at either frequency kills the pair.
    """
    out = np.zeros((64, 256, len(DIFFS)), np.complex128)
    for di, pairs in enumerate(_DPAIRS):
        acc, ref, n = 0.0, None, 0
        for (i, j) in pairs:
            m = np.abs(RECx[:, :, j])
            good = m[inclTx] > 0
            if not good.any():
                continue
            eps = 0.05*np.median(m[inclTx][good])
            D = RECx[:, :, i]*np.conj(RECx[:, :, j])/(m + eps)
            if ref is None:
                ref = D
            else:
                v = np.vdot(ref[inclTx], D[inclTx])          # sum conj(ref) D
                D = D*np.exp(-1j*np.angle(v)) if v != 0 else D
            acc = acc + D; n += 1
        out[:, :, di] = acc/max(n, 1)
    return out


class WaterBackprojector:
    """Cached water-model operators; per-slice cost = 1 adjoint solve/freq.

    The operators are built LAZILY, on the first backproject() call: almost every
    caller uses this class only for extract_rec (the windowed DTFT), which needs
    no PDE at all, and each frequency's block-LU costs ~0.9 GB of GPU.
    """

    def __init__(self, device='cuda'):
        self.device = device
        self.ops = None
        # DTFT window params
        self.twinpre = 0.05 * geomTOFs.max()

    def _ensure_ops(self):
        if self.ops is not None:
            return
        at = np.zeros((N, N))
        vel_w = np.full((N, N), C_WATER)
        SRC = np.zeros((N, N, 64))
        for e in range(64):
            SRC[iy256[TXs[e]], ix256[TXs[e]], e] = SRC_AMP
        self.ops, self.u0_rec, self.virt = [], [], []
        for f in FREQS:
            op = HelmholtzGPU(x, y, vel_w, at, f, SIGN)
            u0, virt = op.solve(SRC, want_virt=True)          # (N,N,64) complex
            self.ops.append(op)
            self.u0_rec.append(u0[iy256, ix256, :].T.astype(np.complex128))  # (64,256)
            self.virt.append(virt.astype(np.complex64))

    @torch.no_grad()
    def extract_rec(self, rf, tv):
        """Windowed DTFT + phase screen + outlier removal (GPU).
        rf: (T,256,64) float32; tv: (T,) s. Returns REC (64,256,len(FREQS)):
        the BASE lines followed by the synthesised DIFFS lines, so it lines up
        with the backprojection frequency list without any caller change. With
        USCT_DIFF unset this is exactly the old behaviour."""
        dev = self.device
        data = torch.from_numpy(rf).to(dev)
        tvec = torch.from_numpy(tv.astype(np.float64)).to(dev)
        dt = float(tv[1]-tv[0])
        DT = torch.exp(-1j*2*np.pi*torch.from_numpy(XFREQS).to(dev)[:,None]*tvec[None,:]) * dt  # (nX,T)
        REC = np.zeros((64, 256, len(XFREQS)), np.complex128)
        for k in range(64):
            tt = torch.from_numpy(geomTOFs[TXs[k]]).to(dev)                  # (256,)
            arg = torch.clamp(tt[None,:]-tvec[:,None], min=0)/self.twinpre   # (T,256)
            win = torch.exp(-0.5*arg**2)
            REC[k] = (DT @ (win*data[:,:,k]).to(torch.complex128)).T.cpu().numpy()
        for fi, f in enumerate(XFREQS):
            REC[:,:,fi] *= np.exp(1j*SIGN*2*np.pi*f*geo_err[TXs, :])         # phase screen
            RD = REC[:,:,fi]; mag = inclTx*np.abs(RD)
            nout = int(np.ceil(0.01*mag.size))
            idxo = np.argpartition(mag.ravel(), -nout)[-nout:]
            RDf = RD.ravel(); RDf[idxo] = 0; REC[:,:,fi] = RDf.reshape(RD.shape)
        REC[np.isnan(REC)] = 0
        if not len(DIFFS):
            return REC[:, :, _BSEL]
        # The phase screen is linear in f, so differencing two SCREENED lines
        # leaves exactly the screen at f1-f2 -- no separate correction needed.
        return np.concatenate([REC[:, :, _BSEL], synth_diff(REC)], 2)

    def backproject(self, REC, k_lp=250.0):
        """REC (64,256,nF) -> per freq, 3 demodulated channels (N,N) float32:
        [lowpass Re(B), lowpass Im(B), lowpass |B|] where B is the COMPLEX
        backprojection sum_tx -conj(sc*VIRT)*lambda. The raw Re(B) FWI gradient
        is an oscillatory interference pattern (carrier ~ 1/lambda); the smooth
        diffraction-tomography term and the envelope carry the structure a CNN
        can use, and the low-pass (k <= k_lp cycles/m) makes 256^2 sampling safe.
        Returns list of nF arrays, each (3, N, N)."""
        self._ensure_ops()
        outs = []
        for fi, f in enumerate(FREQS):
            ADJ = np.zeros((N, N, 64), np.complex128)
            sc = np.zeros(64, np.complex128)
            for e in range(64):
                incl = inclTx[e]
                rsim = self.u0_rec[fi][e, incl]
                rdat = REC[e, incl, fi]
                sc[e] = np.vdot(rsim, rdat) / (np.vdot(rsim, rsim) + 1e-30)
                res = sc[e]*rsim - rdat
                ADJ[iy256[incl], ix256[incl], e] = res
            lam = self.ops[fi].solve(ADJ, adjoint=True)
            B = -(np.conj(sc[None,None,:]*self.virt[fi]) * lam).sum(2)
            ch = np.stack([_lowpass(B.real, k_lp), _lowpass(B.imag, k_lp),
                           _lowpass(np.abs(B), k_lp)])
            outs.append(ch.astype(np.float32))
        return outs


class SeedBackprojector:
    """Backprojection at the per-slice TOF seed model (NOT water).

    Why: for large/high-contrast breasts the residual phase at the water model
    exceeds pi (cycle-skipping), so the water-model gradient is incoherent —
    the same reason FWI needs the TOF seed. Evaluating the first FWI gradient
    AT the TOF model costs per-slice factorizations but the feature actually
    contains the structure.

    Fast path: all frequencies factorized/solved together (HelmholtzGPUMulti,
    batched per-block ops) and the residual/correlation done on GPU — ~2 s/slice
    vs ~6 s for the per-frequency reference path (kept as .reference())."""

    def __init__(self, device='cuda'):
        from .helmholtz_gpu import BandAssembler
        self.device = device
        self.SRC = np.zeros((N, N, 64))
        for e in range(64):
            self.SRC[iy256[TXs[e]], ix256[TXs[e]], e] = SRC_AMP
        fl = (iy256 + N*ix256).astype(np.int64)         # flat idx (y fastest) of elements
        self.fl = torch.from_numpy(fl).to(device)
        self.W = torch.from_numpy(inclTx.astype(np.float32)).to(device)      # (64,256)
        src = np.zeros((N*N, 64), np.complex64)
        src[fl[TXs], np.arange(64)] = SRC_AMP
        self.src_flat = torch.from_numpy(src).to(device)
        self.assemblers = [BandAssembler(x, y, f, SIGN, device=device) for f in FREQS]
        kx = np.fft.fftfreq(N, DX)
        KX, KY = np.meshgrid(kx, kx)
        self._kr = torch.from_numpy(np.sqrt(KX**2 + KY**2)).to(device)
        self._filt = {}
        self._physics_filt = {}
        self._physics_mask = torch.from_numpy(
            (np.sqrt(np.add.outer(y**2, x**2)) <= FOV/2).reshape(-1)
        ).to(device=device, dtype=torch.bool)
        self._pop = None            # persistent CUDA-graphed operator (lazy)

    def _persistent_op(self):
        if self._pop is None:
            from .helmholtz_gpu import HelmholtzGPUMulti
            vel0 = np.full((N, N), C_WATER)
            self._pop = HelmholtzGPUMulti(x, y, vel0, None, FREQS, SIGN,
                                          assemblers=self.assemblers)
            self._pop.enable_graphs(64, graph_factor=True)
        return self._pop

    def _lowpass_gpu(self, imgs, k_cyc_per_m, order=8):
        """Low-pass of a stack (K,N,N) float64 on GPU.
        order: int -> Butterworth of that order; 'brick' -> hard cutoff;
        'raw' -> no filtering (identity), for the filter-shape ablation."""
        if order == 'raw':
            return imgs
        key = (k_cyc_per_m, order)
        if key not in self._filt:
            self._filt[key] = ((self._kr <= k_cyc_per_m).to(torch.float64)
                               if order == 'brick'
                               else 1.0/(1.0 + (self._kr/k_cyc_per_m)**order))
        f = self._filt[key]
        return torch.fft.ifft2(torch.fft.fft2(imgs) * f[None]).real

    def _physics_lowpass(self, k_cyc_per_m, order=8):
        """Float32 low-pass response for the physics-update feature path."""
        key = (float(k_cyc_per_m), int(order))
        if key not in self._physics_filt:
            kr = self._kr.to(torch.float32)
            self._physics_filt[key] = (
                1.0/(1.0 + (kr/float(k_cyc_per_m))**int(order))
            ).to(torch.float32)
        return self._physics_filt[key]

    def _embed(self, vel_tof, tof_grid):
        from scipy.ndimage import map_coordinates
        d = tof_grid[1] - tof_grid[0]
        ci = (x - tof_grid[0]) / d
        GI, GJ = np.meshgrid(ci, ci, indexing='ij')
        vel = map_coordinates(vel_tof.astype(np.float64), [GI.ravel(), GJ.ravel()],
                              order=1, cval=C_WATER, mode='constant').reshape(N, N)
        vel[np.sqrt(np.add.outer(y**2, x**2)) > FOV/2] = C_WATER
        return vel

    def _embed_atten(self, atten_coeff, grid, alpha_power=ALPHA_POWER):
        """Embed public (y,x) k-Wave coefficients and convert for each FREQS."""
        from scipy.ndimage import map_coordinates
        q = np.asarray(atten_coeff)
        if q.dtype != np.float32 or q.ndim != 2 or q.shape[0] != q.shape[1]:
            raise TypeError(f'atten_coeff must be float32 square image, got {q.dtype} {q.shape}')
        if not np.isfinite(q).all():
            raise FloatingPointError('atten_coeff contains NaN or Inf')
        q = np.clip(q, np.float32(0), np.float32(0.25)).astype(np.float32)
        d = grid[1]-grid[0]
        ci = (x-grid[0])/d
        gi, gj = np.meshgrid(ci, ci, indexing='ij')
        model = map_coordinates(q, [gi.ravel(), gj.ravel()], order=1,
                                cval=ATTEN_WATER_COEFF,
                                mode='constant').reshape(N, N).astype(np.float32)
        model[np.sqrt(np.add.outer(y**2, x**2)) > FOV/2] = ATTEN_WATER_COEFF
        return kwave_alpha_to_helmholtz(model, FREQS, alpha_power)

    @torch.no_grad()
    def forward_data(self, vel, grid):
        """Simulate the receiver data used by this backprojector.

        ``vel`` and ``grid`` follow the same convention as :meth:`__call__`.
        The result has shape ``(64, 256, nF)`` and dtype ``complex64``.  This
        deliberately exposes the *consumer's* forward operator: the same grid
        embedding, snapped source/receiver positions, frequencies, boundary
        treatment, and SoS-only physics used by reconstruction.  It is used to
        construct solver-consistent translation targets; it does not alter the
        existing feature path.
        """
        op = self._persistent_op()
        model = self._embed(vel, grid)
        op.refactor(model)
        U = op.solve_graphed(self.src_flat[None].expand(op.F, -1, -1))
        # U[:, self.fl, :] is (nF, receiver, source); expose
        # (source, receiver, nF), matching REC everywhere in this module.
        rs = U[:, self.fl, :].permute(2, 1, 0).contiguous()
        if tuple(rs.shape) != (64, 256, op.F):
            raise RuntimeError(f'unexpected forward-data shape {tuple(rs.shape)}')
        out = rs.cpu().numpy().astype(np.complex64, copy=False)
        del U, rs
        return out

    @torch.no_grad()
    def __call__(self, vel_tof, tof_grid, REC, k_lp=250.0, lp_order=8,
                 angular_weights=None):
        """vel_tof: TOF SoS map on tof_grid (1D coords); REC (64,256,nF).
        Returns list of nF arrays (3*nK,N,N): [lp Re B, lp Im B, lp |B|] per
        cutoff. k_lp may be a scalar or a sequence of cutoffs (cycles/m) —
        multiple demodulation bands from the SAME solve at no extra PDE cost.
        lp_order: Butterworth order (int), 'brick', or 'raw' (no filtering —
        returns one 3-channel group per freq regardless of k_lp).

        angular_weights: optional (G,64) non-negative partition of unity. When
        provided, also returns G transmitter-weighted complex backprojections
        before the transmitter sum. Their Re/Im components sum to the ordinary
        aggregate before float rounding. No extra PDE solve is used."""
        op = self._persistent_op()
        vel = self._embed(vel_tof, tof_grid)
        op.refactor(vel)
        F = op.F
        U = op.solve_graphed(self.src_flat[None].expand(F, -1, -1))            # (F,N^2,64)
        rs = U[:, self.fl, :].permute(0, 2, 1)                                 # (F,64,256)
        rdat = torch.from_numpy(np.ascontiguousarray(REC.transpose(2, 0, 1))) \
                    .to(device=self.device, dtype=torch.complex64)             # (F,64,256)
        W = self.W[None]
        sc = (rs.conj()*rdat*W).sum(-1) / ((rs.conj()*rs*W).sum(-1).real + 1e-30)
        res = (sc[:, :, None]*rs - rdat) * W                                   # (F,64,256)
        # per-frequency relative residual at the seed model. ~0 = simulation
        # explains the data; ~1 = no information; >1.4 = anti-correlated, i.e.
        # the "data" fed in at this frequency is not what the solver models.
        # The only cheap check that a SYNTHESISED difference line is physical.
        self.last_resid = ((res.abs()**2).sum((1, 2))
                           / ((rdat*W).abs()**2).sum((1, 2)).clamp_min(1e-30)
                           ).sqrt().cpu().numpy()
        ADJ = torch.zeros_like(U)
        ADJ[:, self.fl, :] = res.permute(0, 2, 1)
        lam = op.solve_graphed(ADJ, adjoint=True)
        virt = op.vm[:, :, None] * U
        contrib = -(torch.conj(sc[:, None, :]*virt) * lam)                    # (F,N^2,64)
        B = contrib.sum(-1)                                                    # (F,N^2)
        BG = None
        if angular_weights is not None:
            # einsum requires both operands to share dtype; weights remain real
            # valued but are represented as complex64 for this contraction.
            aw = torch.as_tensor(angular_weights, device=self.device,
                                 dtype=contrib.dtype)
            if aw.ndim != 2 or aw.shape[1] != 64:
                raise ValueError(f'angular_weights must be (G,64), got {tuple(aw.shape)}')
            if not torch.allclose(aw.sum(0), torch.ones(64, device=self.device,
                                                        dtype=aw.dtype), atol=2e-6):
                raise ValueError('angular_weights must sum to one for every transmitter')
            BG = torch.einsum('fnq,gq->fgn', contrib, aw)
            rel = (BG.sum(1)-B).abs().amax()/B.abs().amax().clamp_min(1e-20)
            if float(rel) > 2e-5:
                raise RuntimeError(f'angular groups do not reconstruct aggregate: {float(rel):.3g}')
        B2 = B.reshape(F, N, N).transpose(1, 2)                                # (F,Ny,Nx)
        BG2 = (None if BG is None else
               BG.reshape(F, BG.shape[1], N, N).transpose(2, 3))               # (F,G,Ny,Nx)
        del U, lam, virt, ADJ, contrib, BG
        ks = np.atleast_1d(k_lp).astype(float)
        # USCT_KLP_FRAC: interpret the bands as FRACTIONS of the ringing wavenumber 2f/c0,
        # i.e. the collaborator's ringingRemovalFilt convention (his cutoff = 0.5 -> kc =
        # f/c0 = 600/733/867 cyc/m at 0.9/1.1/1.3 MHz). Ours is otherwise a FIXED 250/500
        # cyc/m at every frequency, i.e. 1.2-3.5x more aggressive and not frequency-aware.
        _frac = _env('USCT_KLP_FRAC', '')
        if _frac:
            ks = np.array([float(v) for v in _frac.split(',')])
        fields = torch.stack([B2.real, B2.imag, B2.abs()], 1).to(torch.float64)  # (F,3,N,N)
        if lp_order == 'raw':
            out = fields.float().cpu().numpy()                                 # (F,3,N,N)
            ordinary = [out[fi] for fi in range(F)]
            if BG2 is None:
                return ordinary
            gf = torch.stack([BG2.real, BG2.imag, BG2.abs()], 2).float().cpu().numpy()
            return ordinary, [gf[fi] for fi in range(F)]
        if _frac:
            out = torch.cat([torch.stack(
                [self._lowpass_gpu(fields[fi], float(fr*2.0*FREQS[fi]/C_WATER), lp_order)
                 for fi in range(F)], 0) for fr in ks], 1)                     # (F,3*nK,N,N)
        else:
            out = torch.cat([self._lowpass_gpu(fields.reshape(F*3, N, N), k, lp_order
                                               ).reshape(F, 3, N, N)
                             for k in ks], 1)                                  # (F,3*nK,N,N)
        out = out.float().cpu().numpy()
        ordinary = [out[fi] for fi in range(F)]
        if BG2 is None:
            return ordinary
        gfields = torch.stack([BG2.real, BG2.imag, BG2.abs()], 2).to(torch.float64)
        gout = torch.cat([
            self._lowpass_gpu(gfields.reshape(F*BG2.shape[1]*3, N, N), k, lp_order)
                .reshape(F, BG2.shape[1], 3, N, N)
            for k in ks
        ], 2).float().cpu().numpy()                                             # (F,G,3*nK,N,N)
        return ordinary, [gout[fi] for fi in range(F)]

    @torch.no_grad()
    def attenuation_features(self, vel_tof, atten_coeff, tof_grid, REC,
                             raw_k_lp=(250.0, 500.0), physics_k_lp=250.0,
                             lp_order=8, precond_eps=0.05,
                             alpha_power=ALPHA_POWER, update_mask=None):
        """One attenuation-aware solve yielding raw and coupled update fields.

        atten_coeff is the deployable initializer prediction in k-Wave
        dB/(MHz^y cm), never validation/test ground truth. Per frequency the
        coupled feature order is [SoS update, attenuation update,
        log10 illumination, source coherence]. The attenuation virtual source
        is the exact 1j*SIGN rotation used by run_fwi.
        """
        rec_dtype = np.asarray(REC).dtype
        if rec_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError(f'REC must be complex64/complex128, got {rec_dtype}')
        if int(lp_order) <= 0:
            raise ValueError('lp_order must be a positive integer')

        op = self._persistent_op()
        vel = self._embed(vel_tof, tof_grid)
        atten = self._embed_atten(atten_coeff, tof_grid, alpha_power)
        op.refactor(vel, atten)
        F = op.F
        U = op.solve_graphed(self.src_flat[None].expand(F, -1, -1))
        rs = U[:, self.fl, :].permute(0, 2, 1)
        rdat = torch.from_numpy(np.ascontiguousarray(REC.transpose(2, 0, 1))) \
                    .to(device=self.device, dtype=torch.complex64)
        weights = self.W[None]
        sc = (rs.conj()*rdat*weights).sum(-1) / (
            (rs.conj()*rs*weights).sum(-1).real+1e-30)
        res = (sc[:, :, None]*rs-rdat)*weights
        rel_resid = ((res.abs().square().sum((1, 2)) /
                      (rdat*weights).abs().square().sum((1, 2)).clamp_min(1e-30))
                     .sqrt().to(torch.float32))
        self.last_resid = rel_resid.cpu().numpy()

        adj = torch.zeros_like(U)
        adj[:, self.fl, :] = res.permute(0, 2, 1)
        lam = op.solve_graphed(adj, adjoint=True)
        virt = op.vm[:, :, None]*U
        scaled_sos = (sc[:, None, :]*virt).to(torch.complex64)
        contrib_sos = -(torch.conj(scaled_sos)*lam).to(torch.complex64)
        scaled_atten = (1j*SIGN*scaled_sos).to(torch.complex64)
        contrib_atten = -(torch.conj(scaled_atten)*lam).to(torch.complex64)

        # Established raw feature contract, now evaluated at the joint state.
        b = contrib_sos.sum(-1).reshape(F, N, N).transpose(1, 2)
        raw_fields = torch.stack([b.real, b.imag, b.abs()], 1).to(torch.float64)
        cutoffs = np.atleast_1d(raw_k_lp).astype(float)
        raw = torch.cat([
            self._lowpass_gpu(raw_fields.reshape(F*3, N, N), cutoff, lp_order)
                .reshape(F, 3, N, N)
            for cutoff in cutoffs
        ], 1).to(torch.float32).cpu().numpy()
        raw_out = [raw[fi] for fi in range(F)]

        if update_mask is None:
            mask = self._physics_mask
        else:
            um = torch.as_tensor(update_mask, device=self.device, dtype=torch.bool)
            if tuple(um.shape) != (N, N):
                raise ValueError(f'update_mask must be {(N, N)}, got {tuple(um.shape)}')
            mask = um.transpose(0, 1).reshape(-1)
        filt = self._physics_lowpass(physics_k_lp, lp_order)
        sos_fields, sos_diag = physics_update_fields(
            contrib_sos, scaled_sos, (N, N), mask,
            precond_eps=precond_eps, spectral_filter=filt)
        atten_fields, atten_diag = physics_update_fields(
            contrib_atten, scaled_atten, (N, N), mask,
            precond_eps=precond_eps, spectral_filter=filt)
        coupled = torch.stack([
            sos_fields[:, 0], atten_fields[:, 0],
            sos_fields[:, 1], sos_fields[:, 2]], 1)
        coupled = coupled.transpose(2, 3).contiguous().cpu().numpy().astype(
            np.float32, copy=False)
        diagnostics = {
            'relative_residual': rel_resid.cpu().numpy().astype(np.float32),
            'sos_illum_p95': sos_diag['illum_p95'].cpu().numpy().astype(np.float32),
            'atten_illum_p95': atten_diag['illum_p95'].cpu().numpy().astype(np.float32),
            'sos_coherence_mean': sos_diag['coherence_mean'].cpu().numpy().astype(np.float32),
            'atten_coherence_mean': atten_diag['coherence_mean'].cpu().numpy().astype(np.float32),
        }
        if not all(v.dtype == np.float32 and np.isfinite(v).all()
                   for v in raw_out+[coupled]+list(diagnostics.values())):
            raise FloatingPointError('attenuation-aware feature path emitted non-float32/finite data')
        del U, rs, rdat, res, adj, lam, virt, scaled_sos, scaled_atten
        del contrib_sos, contrib_atten, sos_fields, atten_fields
        return raw_out, [coupled[fi] for fi in range(F)], diagnostics

    @torch.no_grad()
    def physics_features(self, vel_tof, tof_grid, REC, k_lp=250.0,
                         lp_order=8, precond_eps=0.05, update_mask=None,
                         receiver_bias=None, receiver_precision=None):
        """Compute pseudo-Hessian-normalized physics features at ``vel_tof``.

        This opt-in sibling of :meth:`__call__` leaves the established feature
        path untouched. For each frequency it returns three float32 fields:
        ``delta=-g/(Hdiag+eps*p95)``, absolute ``log10(Hdiag)``, and source
        coherence. Dataset normalization is fitted later using TRAIN only.

        ``receiver_bias`` and ``receiver_precision`` are optional, fixed
        model-error terms with public shape ``(F,64,256)``.  They implement
        ``||P [b*s*R(c)-D]||^2``, including the corresponding ``conj(b)*P^2``
        factor in the adjoint source.  Passing neither argument is exactly the
        established path.  The terms are fitted outside this backend from
        TRAIN data only.
        """
        rec_dtype = np.asarray(REC).dtype
        if rec_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError(f'REC must be complex64/complex128, got {rec_dtype}')
        if int(lp_order) <= 0:
            raise ValueError('lp_order must be a positive integer')
        op = self._persistent_op()
        vel = self._embed(vel_tof, tof_grid)
        op.refactor(vel)
        F = op.F
        U = op.solve_graphed(self.src_flat[None].expand(F, -1, -1))
        rs = U[:, self.fl, :].permute(0, 2, 1)
        rdat = torch.from_numpy(np.ascontiguousarray(REC.transpose(2, 0, 1))) \
                    .to(device=self.device, dtype=torch.complex64)
        expected_shape = (F, 64, 256)
        if receiver_bias is None:
            bias = torch.ones(expected_shape, device=self.device, dtype=torch.complex64)
        else:
            rb = np.asarray(receiver_bias)
            if rb.shape != expected_shape or rb.dtype != np.complex64:
                raise TypeError('receiver_bias must be complex64 with shape '
                                f'{expected_shape}, got {rb.dtype} {rb.shape}')
            if not np.isfinite(rb).all():
                raise FloatingPointError('receiver_bias contains NaN or Inf')
            bias = torch.from_numpy(np.ascontiguousarray(rb)).to(self.device)
        if receiver_precision is None:
            precision = torch.ones(expected_shape, device=self.device, dtype=torch.float32)
        else:
            rp = np.asarray(receiver_precision)
            if rp.shape != expected_shape or rp.dtype != np.float32:
                raise TypeError('receiver_precision must be float32 with shape '
                                f'{expected_shape}, got {rp.dtype} {rp.shape}')
            if not np.isfinite(rp).all() or np.any(rp < 0):
                raise ValueError('receiver_precision must be finite and non-negative')
            precision = torch.from_numpy(np.ascontiguousarray(rp)).to(self.device)

        Wt = self.W[None]
        weighted = Wt*precision.square()
        model_rs = bias*rs
        sc = (model_rs.conj()*rdat*weighted).sum(-1) / (
            (model_rs.conj()*model_rs*weighted).sum(-1).real + 1e-30)
        raw_res = sc[:, :, None]*model_rs-rdat
        # d/dR ||P(bR-D)||^2 = conj(b) P^2 (bR-D).  Wt is
        # binary, hence including it once is equivalent to Wt**2.
        adj_res = bias.conj()*raw_res*weighted
        rel_resid = (((raw_res*precision*Wt).abs().square().sum((1, 2)) /
                      (rdat*precision*Wt).abs().square().sum((1, 2)).clamp_min(1e-30))
                     .sqrt().to(torch.float32))
        ADJ = torch.zeros_like(U)
        ADJ[:, self.fl, :] = adj_res.permute(0, 2, 1)
        lam = op.solve_graphed(ADJ, adjoint=True)
        virt = op.vm[:, :, None]*U
        scaled_virtual = sc[:, None, :]*virt
        contrib = -(torch.conj(scaled_virtual)*lam)

        if update_mask is None:
            mask = self._physics_mask
        else:
            # Solver flattening is y-fastest (Fortran order), whereas public
            # images are (y,x) NumPy order. Convert explicitly before flattening.
            um = torch.as_tensor(update_mask, device=self.device, dtype=torch.bool)
            if tuple(um.shape) != (N, N):
                raise ValueError(f'update_mask must be {(N, N)}, got {tuple(um.shape)}')
            mask = um.transpose(0, 1).reshape(-1)
        fields, diag = physics_update_fields(
            contrib.to(torch.complex64), scaled_virtual.to(torch.complex64),
            (N, N), mask, precond_eps=precond_eps,
            spectral_filter=self._physics_lowpass(k_lp, lp_order))
        diag['relative_residual'] = rel_resid
        # Restore public (y,x) orientation, matching the established B2 path.
        out = fields.transpose(2, 3).contiguous().cpu().numpy().astype(np.float32, copy=False)
        diagnostics = {k: v.cpu().numpy().astype(np.float32, copy=False)
                       for k, v in diag.items()}
        del U, rs, rdat, raw_res, adj_res, ADJ, lam, virt, scaled_virtual
        del contrib, fields, bias, precision, weighted, model_rs
        return [out[fi] for fi in range(F)], diagnostics

    def reference(self, vel_tof, tof_grid, REC, k_lp=250.0):
        """Original per-frequency path (complex128 correlate on CPU) — kept to
        validate the fast path; this is what generated the training dataset."""
        vel = self._embed(vel_tof, tof_grid)
        at = np.zeros((N, N))
        outs = []
        for fi, f in enumerate(FREQS):
            op = HelmholtzGPU(x, y, vel, at, f, SIGN)
            wv, virt = op.solve(self.SRC, want_virt=True)
            ADJ = np.zeros((N, N, 64), np.complex128)
            sc = np.zeros(64, np.complex128)
            for e in range(64):
                incl = inclTx[e]
                rsim = wv[iy256[incl], ix256[incl], e]
                rdat = REC[e, incl, fi]
                sc[e] = np.vdot(rsim, rdat) / (np.vdot(rsim, rsim) + 1e-30)
                ADJ[iy256[incl], ix256[incl], e] = sc[e]*rsim - rdat
            lam = op.solve(ADJ, adjoint=True)
            B = -(np.conj(sc[None,None,:]*virt) * lam).sum(2)
            ch = np.stack([_lowpass(B.real, k_lp), _lowpass(B.imag, k_lp),
                           _lowpass(np.abs(B), k_lp)])
            outs.append(ch.astype(np.float32))
            del op
        return outs


# ------------------------------------------------------------------ TOF recon
class TOFRecon:
    """Fast straight-ray TOF SOS tomography (geometry cached; ~0.3s/slice)."""

    def __init__(self, device='cuda', NG=160, NPTS=300):
        """Cache ray geometry for the standard constant water-bias correction."""
        self.device = device; self.NG = NG
        dev = device
        elt = el[TXs]; Tx2, Rx2 = 64, 256
        TA = np.repeat(elt[:,0], Rx2); TB = np.repeat(elt[:,1], Rx2)
        RA = np.tile(el[:,0], Tx2);    RB = np.tile(el[:,1], Tx2)
        ch = np.sqrt((TA-RA)**2 + (TB-RB)**2)
        self.perp = np.abs((RA-TA)*(-TB)-(RB-TB)*(-TA))/np.maximum(ch, 1e-9)
        self.chord = ch
        g = np.linspace(-FOV/2, FOV/2, NG).astype(np.float32); da = g[1]-g[0]
        self.gtof = g
        fr = np.linspace(0, 1, NPTS, dtype=np.float32)[None]
        PA = TA[:,None]+fr*(RA-TA)[:,None]; PB = TB[:,None]+fr*(RB-TB)[:,None]
        fa = (PA-g[0])/da; fb = (PB-g[0])/da
        i0 = np.floor(fa).astype(np.int64); j0 = np.floor(fb).astype(np.int64)
        wa = fa-i0; wb = fb-j0
        inb = (i0>=0)&(i0<NG-1)&(j0>=0)&(j0<NG-1)
        i0 = np.clip(i0,0,NG-2); j0 = np.clip(j0,0,NG-2)
        fl = lambda i,j: i*NG+j
        idxs = np.stack([fl(i0,j0),fl(i0,j0+1),fl(i0+1,j0),fl(i0+1,j0+1)],0)
        wts = np.stack([(1-wa)*(1-wb),(1-wa)*wb,wa*(1-wb),wa*wb],0)*inb[None]
        NR = len(ch)
        self.it_ = torch.from_numpy(idxs).to(dev).reshape(4,-1)
        self.wt  = torch.from_numpy(wts.astype(np.float32)).to(dev).reshape(4,-1)
        self.seg = torch.from_numpy((ch/NPTS).astype(np.float32)).to(dev)
        self.rop = torch.arange(NR, device=dev).repeat_interleave(NPTS)
        self.NR = NR
        aa, bb = np.meshgrid(g, g, indexing='ij')
        self.ring = torch.from_numpy((np.sqrt(aa**2+bb**2) <= FOV/2).astype(np.float32)).to(dev).reshape(-1)
        r = int(3*1.3); xs = torch.arange(-r, r+1, device=dev, dtype=torch.float32)
        g1 = torch.exp(-xs**2/(2*1.69)); g1 /= g1.sum()
        self.Gk = torch.outer(g1, g1)[None,None]; self.Gr = r

    @torch.no_grad()
    def __call__(self, rf, tv, tof_pick=None, thresh=0.2):
        """tof_pick: optional (256,64) array of pre-picked arrival times (s). When
        given, the internal threshold pick is bypassed and only the water-bias fit
        + SIRT run. Used to compare pick rules that differ in how much of the
        WAVEFORM they use -- a first-break threshold is nearly invariant to the
        3D/2D difference, while amplitude/shape-based picks are not.
        thresh: envelope fraction for the default first-break pick."""
        dev = self.device; NG = self.NG
        xt = torch.from_numpy(rf).to(dev); env = xt.abs()
        T, Rx, Tx = env.shape
        peak = env.max(0).values
        idx = torch.argmax((env > (thresh*peak)[None]).float(), 0)
        flat = env.permute(1,2,0).reshape(Rx*Tx, T)
        i = idx.clamp(1, T-2).reshape(-1); ar = torch.arange(Rx*Tx, device=dev)
        ym, y0, yp = flat[ar,i-1], flat[ar,i], flat[ar,i+1]
        den = ym-2*y0+yp
        sh = (0.5*(ym-yp)/torch.where(den.abs()<1e-6, torch.ones_like(den), den)).clamp(-1,1)
        tof = (float(tv[0]) + (idx.float()+sh.reshape(Rx,Tx))*float(tv[1]-tv[0])).cpu().numpy()
        if tof_pick is not None:
            tof = np.asarray(tof_pick, np.float64)
        TOF = tof.T.reshape(-1)
        ch = self.chord
        w = ((ch > 0.30*FOV) & (TOF > ch/1650.) & (TOF < ch/1350.)).astype(np.float32)
        exc = TOF - ch/C_WATER
        water = (self.perp > 0.058) & (w > 0)
        bias = float(np.median(exc[water])) if water.sum() > 50 else 0.0
        dtof = torch.from_numpy((exc-bias).astype(np.float32)).to(dev)
        wr = torch.from_numpy(w).to(dev)
        proj = lambda s: torch.zeros(self.NR, device=dev).index_add_(
            0, self.rop, sum(self.wt[c]*s[self.it_[c]] for c in range(4)))*self.seg
        def bp(r):
            v = (r*self.seg)[self.rop]; o = torch.zeros(NG*NG, device=dev)
            for c in range(4): o.index_add_(0, self.it_[c], self.wt[c]*v)
            return o
        blur = lambda v: torch.nn.functional.conv2d(v.view(1,1,NG,NG), self.Gk, padding=self.Gr).view(-1)
        Rr = proj(torch.ones(NG*NG, device=dev)).clamp_min(1e-9)
        Cc = bp(wr).clamp_min(1e-9)
        ds = torch.zeros(NG*NG, device=dev)
        smin, smax = 1/1700.-1/C_WATER, 1/1350.-1/C_WATER
        for _ in range(50):
            res = wr*(dtof - proj(ds))
            ds = ds + 1.2*bp(res/Rr)/Cc*self.ring
            ds = (blur(ds)*self.ring).clamp(smin, smax)
        sos = (1.0/(1.0/C_WATER + ds)).reshape(NG, NG)
        sos[self.ring.reshape(NG, NG) < 0.5] = C_WATER
        return sos.cpu().numpy()


def resample_to_fov(img, src_grid, npix=NPIX, fov=FOV):
    """Resample an image on src_grid (1D coords, both axes) to npix^2 over fov."""
    from scipy.ndimage import map_coordinates
    gout = np.linspace(-fov/2, fov/2, npix)
    d = src_grid[1]-src_grid[0]
    ci = (gout - src_grid[0]) / d
    GI, GJ = np.meshgrid(ci, ci, indexing='ij')
    return map_coordinates(img.astype(np.float64), [GI.ravel(), GJ.ravel()],
                           order=1, mode='nearest').reshape(npix, npix)
