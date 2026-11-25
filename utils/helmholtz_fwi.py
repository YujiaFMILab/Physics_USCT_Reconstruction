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
Frequency-domain Helmholtz forward model + FWI helpers (Python port).

Faithful port of Functions/HelmholtzSolver.m + stencilOptParams.m
(optimized 9-point stencil with PML, Chen/Cheng/Feng/Wu 2013). Used to build a
Python/torch multi-frequency waveform-inversion pipeline seeded from the fast
TOF SOS map.

Grid/index conventions match the MATLAB exactly:
  * vel, atten, all maps are (Ny, Nx)
  * linear index lin(x,y) = y + Ny*x  (0-based, y fastest == column-major 'F')
  * sign_conv = -1  -> exp(-ikr)
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def stencil_opt_params(vmin, vmax, f, h, g):
    """Optimal 9-point stencil params (b fixed to 5/6). Port of stencilOptParams.m."""
    l, r = 100, 10
    Gmin = vmin / (f * h); Gmax = vmax / (f * h)
    m = np.arange(1, l + 1); n = np.arange(1, r + 1)
    theta = (m - 1) * np.pi / (4 * (l - 1))
    G = 1.0 / (1.0 / Gmax + ((n - 1) / (r - 1)) * (1.0 / Gmin - 1.0 / Gmax))
    TH, GG = np.meshgrid(theta, G)
    P = np.cos(g * 2 * np.pi * np.cos(TH) / GG)
    Q = np.cos(2 * np.pi * np.sin(TH) / GG)
    S1 = (1 + 1 / g**2) * (GG**2) * (1 - P - Q + P * Q)
    S2 = (np.pi**2) * (2 - P - Q)
    S3 = (2 * np.pi**2) * (1 - P * Q)
    S4 = 2 * np.pi**2 + (GG**2) * ((1 + 1 / g**2) * P * Q - P - Q / g**2)
    b = 5.0 / 6.0
    A = np.stack([S2.ravel(), S3.ravel()], 1)
    yv = S4.ravel() - b * S1.ravel()
    d, e = np.linalg.solve(A.T @ A, A.T @ yv)
    return b, d, e


def build_helmholtz(x, y, vel, atten, f, sign_conv=-1, a0=10.0, L_PML=9.0e-3):
    """Assemble the sparse Helmholtz operator H (Ny*Nx square), PML factor C, and
    complex velocity V. Returns (H_csc, C, V). Mirrors HelmholtzSolver.m."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    Nx, Ny = x.size, y.size
    h = np.mean(np.diff(x)); gh = np.mean(np.diff(y)); g = gh / h
    xmin, xmax = x.min(), x.max(); ymin, ymax = y.min(), y.max()

    SI = atten / (2 * np.pi)
    V = 1.0 / (1.0 / vel + 1j * SI * np.sign(sign_conv))
    k = 2 * np.pi * f / V
    k2 = k * k                                                  # (Ny,Nx)

    # PML on the doubled (staggered) grid
    xe = np.linspace(xmin, xmax, 2 * (Nx - 1) + 1)
    ye = np.linspace(ymin, ymax, 2 * (Ny - 1) + 1)
    Xe, Ye = np.meshgrid(xe, ye)                                # (2Ny-1, 2Nx-1)
    xctr = (xmin + xmax) / 2; xspan = (xmax - xmin) / 2
    yctr = (ymin + ymax) / 2; yspan = (ymax - ymin) / 2
    sx = 2 * np.pi * a0 * f * (np.maximum(np.abs(Xe - xctr) - xspan + L_PML, 0) / L_PML) ** 2
    sy = 2 * np.pi * a0 * f * (np.maximum(np.abs(Ye - yctr) - yspan + L_PML, 0) / L_PML) ** 2
    ex = 1 + 1j * sx * np.sign(sign_conv) / (2 * np.pi * f)
    ey = 1 + 1j * sy * np.sign(sign_conv) / (2 * np.pi * f)
    A = (ey / ex)[0::2, 1::2]                                   # (Ny, Nx-1)
    B = (ex / ey)[1::2, 0::2]                                   # (Ny-1, Nx)
    C = (ex * ey)[0::2, 0::2]                                   # (Ny, Nx)

    b, d, e = stencil_opt_params(vel.min(), vel.max(), f, h, g)

    def lin(xi, yi):  # 0-based column-major (y fastest)
        return yi + Ny * xi

    # interior node index grids (0-based): iy in 1..Ny-2, ix in 1..Nx-2
    iy = np.arange(1, Ny - 1); ix = np.arange(1, Nx - 1)
    IX, IY = np.meshgrid(ix, iy)                                # both (Ny-2, Nx-2)
    row = lin(IX, IY).ravel()
    h2 = h * h

    def add(dx, dy, val):
        rows.append(row)
        cols.append(lin(IX + dx, IY + dy).ravel())
        vals.append(val.ravel())

    rows, cols, vals = [], [], []
    # Center
    add(0, 0, (1 - d - e) * C[IY, IX] * k2[IY, IX]
        - b * (A[IY, IX] + A[IY, IX - 1] + B[IY, IX] / g**2 + B[IY - 1, IX] / g**2) / h2)
    # Left
    add(-1, 0, (b * A[IY, IX - 1] - ((1 - b) / 2) * (B[IY, IX - 1] / g**2 + B[IY - 1, IX - 1] / g**2)) / h2
        + (d / 4) * C[IY, IX - 1] * k2[IY, IX - 1])
    # Right
    add(1, 0, (b * A[IY, IX] - ((1 - b) / 2) * (B[IY, IX + 1] / g**2 + B[IY - 1, IX + 1] / g**2)) / h2
        + (d / 4) * C[IY, IX + 1] * k2[IY, IX + 1])
    # Down (y-1)
    add(0, -1, (b * B[IY - 1, IX] / g**2 - ((1 - b) / 2) * (A[IY - 1, IX] + A[IY - 1, IX - 1])) / h2
        + (d / 4) * C[IY - 1, IX] * k2[IY - 1, IX])
    # Up (y+1)
    add(0, 1, (b * B[IY, IX] / g**2 - ((1 - b) / 2) * (A[IY + 1, IX] + A[IY + 1, IX - 1])) / h2
        + (d / 4) * C[IY + 1, IX] * k2[IY + 1, IX])
    # Bottom Left
    add(-1, -1, (((1 - b) / 2) * (A[IY - 1, IX - 1] + B[IY - 1, IX - 1] / g**2)) / h2
        + (e / 4) * C[IY - 1, IX - 1] * k2[IY - 1, IX - 1])
    # Bottom Right
    add(1, -1, (((1 - b) / 2) * (A[IY - 1, IX] + B[IY - 1, IX + 1] / g**2)) / h2
        + (e / 4) * C[IY - 1, IX + 1] * k2[IY - 1, IX + 1])
    # Top Left
    add(-1, 1, (((1 - b) / 2) * (A[IY + 1, IX - 1] + B[IY, IX - 1] / g**2)) / h2
        + (e / 4) * C[IY + 1, IX - 1] * k2[IY + 1, IX - 1])
    # Top Right
    add(1, 1, (((1 - b) / 2) * (A[IY + 1, IX] + B[IY, IX + 1] / g**2)) / h2
        + (e / 4) * C[IY + 1, IX + 1] * k2[IY + 1, IX + 1])

    # Dirichlet boundary (diagonal = 1)
    bx, by = [], []
    for xi in range(Nx):
        for yi in (0, Ny - 1):
            bx.append(lin(xi, yi))
    for yi in range(Ny):
        for xi in (0, Nx - 1):
            by.append(lin(xi, yi))
    bnd = np.unique(np.array(bx + by))
    rows.append(bnd); cols.append(bnd); vals.append(np.ones(bnd.size))

    R = np.concatenate(rows); Cc = np.concatenate(cols); Vv = np.concatenate(vals).astype(np.complex128)
    H = sp.csc_matrix((Vv, (R, Cc)), shape=(Nx * Ny, Nx * Ny))
    return H, C, V


class Helmholtz:
    """Factorized Helmholtz operator: forward/adjoint multi-RHS solves + virtual source."""
    def __init__(self, x, y, vel, atten, f, sign_conv=-1, a0=10.0, L_PML=9.0e-3):
        self.Nx, self.Ny = x.size, y.size
        self.f = f
        self.H, self.C, self.V = build_helmholtz(x, y, vel, atten, f, sign_conv, a0, L_PML)
        self.lu = splu(self.H)

    def solve(self, src, adjoint=False, want_virt=False):
        """src: (Ny, Nx, K) real/complex sources -> wavefield (Ny, Nx, K) complex.
        Optionally also returns virtual sources 8 pi^2 f^2 (C/V) u."""
        Ny, Nx = self.Ny, self.Nx
        K = src.shape[2]
        B = src.reshape(Ny * Nx, K, order='F').astype(np.complex128)
        trans = 'H' if adjoint else 'N'
        U = self.lu.solve(B, trans=trans)
        wv = U.reshape(Ny, Nx, K, order='F')
        if want_virt:
            vm = (8 * (np.pi**2) * (self.f**2)) * (self.C / self.V)
            return wv, vm[:, :, None] * wv
        return wv


def ringing_removal(x, y, img, c0, f, cutoff=0.75, ord=np.inf):
    """Radial low-pass on the gradient image. Port of ringingRemovalFilt.m."""
    Nx = x.size; dx = np.mean(np.diff(x)); Ny = y.size; dy = np.mean(np.diff(y))
    kx = np.fft.fftshift(((np.arange(Nx)) / Nx) / dx); kx[kx >= 1/(2*dx)] -= 1/dx
    ky = np.fft.fftshift(((np.arange(Ny)) / Ny) / dy); ky[ky >= 1/(2*dy)] -= 1/dy
    KX, KY = np.meshgrid(kx, ky)
    kco = (2 * f / c0) * cutoff
    rf = 1.0 / (1.0 + ((KX**2 + KY**2) / kco**2) ** ord)
    return np.real(np.fft.ifft2(np.fft.ifftshift(rf * np.fft.fftshift(np.fft.fft2(img)))))


def extract_freq_data(fsa, time_vec, geomTOFs, txElems, fDATA,
                      sos_pre=0.05, sos_post=np.inf):
    """DTFT + geometric windowing. fsa: [Nt, 256, numTx]. Returns REC_DATA [numTx,256,nFreq]."""
    Nt, Nrx, numTx = fsa.shape
    dt = np.mean(np.diff(time_vec))
    DTFT = np.exp(-1j * 2 * np.pi * np.outer(fDATA, time_vec)) * dt      # [nF, Nt]
    twinpre = sos_pre * geomTOFs.max(); twinpost = sos_post * geomTOFs.max()
    REC = np.zeros((numTx, Nrx, len(fDATA)), np.complex128)
    for k in range(numTx):
        times_tx = geomTOFs[txElems[k], :]                              # [256]
        TT = times_tx[None, :]; TIME = time_vec[:, None]                # [Nt,256]
        win = np.exp(-0.5 * (np.maximum(TIME - TT, 0)/twinpost + np.maximum(TT - TIME, 0)/twinpre) ** 2)
        REC[k] = (DTFT @ (win * fsa[:, :, k])).T                        # [256,nF]
    return REC


def evaluate_receiver_mismatch(x, y, vel, atten, receiver_data, ind, txElems,
                               tx_include, elemInclude, frequency_hz,
                               sign_conv=-1, a0=10.0, L_PML=9.0e-3, solver='cpu',
                               fixed_source_gains=None):
    """Independently forward-evaluate the source-scaled squared RF mismatch.

    receiver_data is [selected transmitter, receiver] at ONE frequency. This
    routine does not use the optimizer's cached wavefields or residual history.
    """
    if solver == 'gpu':
        from .helmholtz_gpu import HelmholtzGPU as HSClass
    else:
        HSClass = Helmholtz
    if fixed_source_gains is not None:
        fixed_source_gains = np.asarray(fixed_source_gains, dtype=np.complex128)
        if fixed_source_gains.shape != (len(tx_include),) or not np.isfinite(fixed_source_gains).all():
            raise ValueError('Fixed gains must be finite, one per selected transmitter')
    ny, nx = vel.shape
    source = np.zeros((ny, nx, len(tx_include)))
    for k, tx in enumerate(tx_include):
        node = ind[txElems[tx]]
        source[node % ny, node // ny, k] = 1.0
    hs = HSClass(x, y, vel, atten, frequency_hz, sign_conv, a0, L_PML)
    wave = hs.solve(source).reshape(ny * nx, len(tx_include), order='F')
    numerator = denominator = 0.0
    for k, tx in enumerate(tx_include):
        include = elemInclude[txElems[tx]]
        predicted = wave[ind[include], k]
        observed = receiver_data[k, include]
        scale = (np.vdot(predicted, observed) / (np.vdot(predicted, predicted) + 1e-30)
                 if fixed_source_gains is None else fixed_source_gains[k])
        numerator += np.sum(np.abs(scale * predicted - observed) ** 2)
        denominator += np.sum(np.abs(observed) ** 2)
    return float(numerator / (denominator + 1e-30))


def run_fwi(x, y, VEL_INIT, REC_DATA, ind, txElems, tx_include, elemInclude,
            fDATA, niterSoS, niterAtten, sign_conv=-1, a0=10.0, L_PML=9.0e-3,
            cutoff=0.75, ord=np.inf, step_frac=1.0, grad_smooth=0.0,
            precond_eps=0.0, update_mask=None, callback=None, verbose=True,
            solver='cpu', convergence_rtol=None, convergence_window=10,
            minimum_iterations=25, save_snapshots=True, frequency_callback=None,
            ATTEN_INIT=None, project_attenuation_nonnegative=False,
            evaluate_last_update=False, fixed_source_gains=None,
            attenuation_dispersion_tangent=0.0):
    """Multi-frequency Helmholtz adjoint-state nonlinear-CG FWI. Mirrors
    MultiFrequencyWaveformInv3DPhantom.m. Returns dict with VEL/ATTEN + per-iter snapshots.
    ind: 0-based column-major grid index of each of 256 elements.
    solver: 'cpu' (scipy splu, double) or 'gpu' (torch block-LU, single; ~10x faster)."""
    # Opt-in diagnostic extension. Defaults reproduce the nondispersive operator.
    # A nonzero tangent links real/imaginary slowness updates for AA: VEL then
    # denotes phase velocity, while EOS_VEL denotes the underlying EOS parameter.
    tangent = float(attenuation_dispersion_tangent)
    if not np.isfinite(tangent):
        raise ValueError('Dispersion tangent must be finite')
    if tangent and (convergence_rtol is None or len(fDATA) != 1 or any(niterSoS)):
        raise ValueError('Dispersive diagnostic requires one frequency, fixed EOS SoS, and evaluated-state tracking')
    if fixed_source_gains is not None:
        fixed_source_gains = np.asarray(fixed_source_gains, dtype=np.complex128)
        if fixed_source_gains.shape != (len(tx_include), len(fDATA)) or not np.isfinite(fixed_source_gains).all():
            raise ValueError('Fixed gains must have shape (selected transmitters, frequencies)')
    if convergence_rtol is not None and any(s and a for s, a in zip(niterSoS, niterAtten)):
        raise ValueError('Residual-controlled joint FWI must run SoS and attenuation '
                         'as separate phases so a SoS plateau cannot skip attenuation')
    if frequency_callback is not None and any(niterAtten):
        raise ValueError('The legacy frequency callback exports SoS only; use the '
                         'returned matched VEL/ATTEN pair for attenuation phases')
    if convergence_rtol is not None and convergence_window < 2:
        raise ValueError('Convergence window must contain at least two evaluations')
    if frequency_callback is not None and convergence_rtol is None:
        raise ValueError('Per-frequency best maps require evaluated-map residual tracking')
    if evaluate_last_update and convergence_rtol is None:
        raise ValueError('Terminal evaluation requires evaluated-map residual tracking')
    import time as _t
    solver_started = _t.perf_counter()
    diagnostic_overhead = 0.0
    if solver == 'gpu':
        from .helmholtz_gpu import HelmholtzGPU as _HS
    else:
        _HS = Helmholtz
    Ny, Nx = VEL_INIT.shape
    VEL = VEL_INIT.astype(np.float64).copy()
    ATTEN = (np.zeros((Ny, Nx)) if ATTEN_INIT is None else
             np.asarray(ATTEN_INIT, dtype=np.float64).copy())
    if ATTEN.shape != VEL.shape or not np.isfinite(ATTEN).all():
        raise ValueError('Initial attenuation must be a finite map matching VEL_INIT')
    if project_attenuation_nonnegative and np.any(ATTEN < 0):
        raise ValueError('Nonnegative attenuation projection requires a nonnegative seed')
    SLOW = 1.0 / VEL + (tangent + 1j * np.sign(sign_conv)) * ATTEN / (2 * np.pi)
    if tangent:
        VEL = 1.0 / np.real(SLOW)
    numTx_ds = len(tx_include)
    c0_filt = float(VEL.mean())

    # source images at Tx element nodes
    SRC = np.zeros((Ny, Nx, numTx_ds))
    for e in range(numTx_ds):
        g = ind[txElems[tx_include[e]]]                                 # flat idx
        SRC[g % Ny, g // Ny, e] = 1.0
    inclTx = elemInclude[[txElems[tx_include[e]] for e in range(numTx_ds)], :]  # [numTx_ds,256]
    ind_all = ind                                                       # [256]

    mask = np.ones((Ny, Nx)) if update_mask is None else update_mask.astype(float)
    search_dir = np.zeros((Ny, Nx)); grad_prev = np.zeros((Ny, Nx))
    snaps = []; misfit_hist = []; evaluation_history = []; frequency_summary = []
    # best iterate WITHIN the current frequency (guards step overshoot); misfit is
    # only comparable within one frequency, so we never compare across frequencies.
    best_vel_freq = VEL.copy(); best_atten_freq = ATTEN.copy(); best_mis_freq = np.inf
    for fi, f in enumerate(fDATA):
        frequency_started = _t.perf_counter()
        best_iteration = None
        best_frequency_seconds = None
        best_cumulative_seconds = None
        requested_updates = niterSoS[fi] + niterAtten[fi]
        nloc = requested_updates + int(evaluate_last_update)
        best_history = []
        stop_reason = 'iteration_budget'
        evaluations = 0
        for it in range(nloc):
            t0 = _t.time()
            if it == 0 or it == niterSoS[fi]:
                search_dir[:] = 0; grad_prev[:] = 0
            if it == 0:                                   # new frequency -> reset best tracker
                best_vel_freq = VEL.copy(); best_atten_freq = ATTEN.copy(); best_mis_freq = np.inf
            updateAtten = niterAtten[fi] > 0 and it >= niterSoS[fi]

            HS = _HS(x, y, VEL, ATTEN, f, sign_conv, a0, L_PML)
            WV, VIRT = HS.solve(SRC, adjoint=False, want_virt=True)
            if updateAtten:
                VIRT = (tangent + 1j * np.sign(sign_conv)) * VIRT
            WVflat = WV.reshape(Ny * Nx, numTx_ds, order='F')

            scaling = np.zeros(numTx_ds, np.complex128)
            ADJ = np.zeros((Ny, Nx, numTx_ds), np.complex128)
            misfit = 0.0; datnorm = 0.0
            for e in range(numTx_ds):
                incl = inclTx[e]
                nodes = ind_all[incl]
                rsim = WVflat[nodes, e]
                rdat = REC_DATA[e, incl, fi]
                sc = (np.vdot(rsim, rdat) / (np.vdot(rsim, rsim) + 1e-30)
                      if fixed_source_gains is None else fixed_source_gains[e, fi])
                scaling[e] = sc
                adj = np.zeros(Ny * Nx, np.complex128)
                adj[nodes] = sc * rsim - rdat
                ADJ[:, :, e] = adj.reshape(Ny, Nx, order='F')
                misfit += np.sum(np.abs(sc * rsim - rdat) ** 2)
                datnorm += np.sum(np.abs(rdat) ** 2)
            relmisfit = misfit / (datnorm + 1e-30)
            evaluated_at = _t.perf_counter()
            evaluations += 1
            if convergence_rtol is not None:
                if not np.isfinite(relmisfit):
                    raise FloatingPointError('Non-finite FWI receiver misfit')
                # This residual belongs to the current, PRE-update medium.
                # Preserve that evaluated map, rather than its unevaluated update.
                if relmisfit < best_mis_freq:
                    best_mis_freq = relmisfit
                    best_vel_freq = VEL.copy()
                    best_atten_freq = ATTEN.copy()
                    best_iteration = it + 1
                    best_frequency_seconds = evaluated_at - frequency_started
                    best_cumulative_seconds = evaluated_at - solver_started - diagnostic_overhead
                best_history.append(best_mis_freq)
                misfit_hist.append(relmisfit)
                evaluation_history.append(dict(
                    frequency_mhz=float(f / 1e6), iteration=it + 1,
                    relative_misfit=float(relmisfit),
                    best_relative_misfit=float(best_mis_freq),
                    parameter='attenuation' if updateAtten else 'sos'))
                if evaluate_last_update and it == requested_updates:
                    # Evaluate the medium after the requested final update, but
                    # do not compute or time an extra, discarded optimizer step.
                    break
                if (evaluations >= minimum_iterations and
                        len(best_history) > convergence_window):
                    old = best_history[-convergence_window - 1]
                    gain = (old - best_mis_freq) / max(old, 1e-30)
                    if gain < convergence_rtol:
                        stop_reason = 'rf_misfit_plateau'
                        print(f'  f={f/1e6:.2f}MHz plateau after {evaluations} '
                              f'evaluations; best={best_mis_freq:.6f}', flush=True)
                        break
            ADJW = HS.solve(ADJ, adjoint=True)

            grad = np.zeros((Ny, Nx))
            illum = np.zeros((Ny, Nx))
            for e in range(numTx_ds):
                sv = scaling[e] * VIRT[:, :, e]
                grad += -np.real(np.conj(sv) * ADJW[:, :, e])
                illum += np.abs(sv) ** 2                          # pseudo-Hessian diag
            grad = grad * mask                                   # update only inside breast mask
            if precond_eps > 0:                                  # illumination preconditioning (masked)
                ref = np.percentile(illum[mask > 0], 95) if (mask > 0).any() else illum.max()
                grad = grad / (illum + precond_eps * ref)
            grad = ringing_removal(x, y, grad, c0_filt, f, cutoff, ord)
            if grad_smooth > 0:
                from scipy.ndimage import gaussian_filter
                grad = gaussian_filter(grad, grad_smooth)
            grad = grad * mask

            if it == 0 or it == niterSoS[fi]:
                beta = 0.0
            else:
                gp = grad_prev.ravel(); gg = grad.ravel()
                betaPR = (gg @ (gg - gp)) / (gp @ gp + 1e-30)
                betaFR = (gg @ gg) / (gp @ gp + 1e-30)
                beta = min(max(betaPR, 0.0), betaFR)
            search_dir = beta * search_dir - grad
            if convergence_rtol is not None and np.sum(grad * search_dir) >= 0:
                search_dir = -grad
            grad_prev = grad.copy()

            PERT = HS.solve(VIRT * search_dir[:, :, None], adjoint=False)
            PERTflat = PERT.reshape(Ny * Nx, numTx_ds, order='F')
            dREC = np.zeros((numTx_ds, 256), np.complex128)
            for e in range(numTx_ds):
                incl = inclTx[e]; nodes = ind_all[incl]
                dREC[e, incl] = -scaling[e] * PERTflat[nodes, e]

            num = -(grad.ravel() @ search_dir.ravel())
            den = np.vdot(dREC.ravel(), dREC.ravel()).real + 1e-30
            alpha = step_frac * num / den

            if updateAtten:
                SI = np.sign(sign_conv) * np.imag(SLOW) + alpha * search_dir
                if project_attenuation_nonnegative:
                    SI = np.maximum(SI, 0.0)
                base_real = np.real(SLOW)
                if tangent:
                    base_real = base_real - tangent * np.sign(sign_conv) * np.imag(SLOW)
                SLOW = base_real + (tangent + 1j * np.sign(sign_conv)) * SI
            else:
                SLOW = SLOW + alpha * search_dir
            VEL = 1.0 / np.real(SLOW)
            ATTEN = 2 * np.pi * np.imag(SLOW) * np.sign(sign_conv)

            if save_snapshots:
                snaps.append(VEL.copy())
            if convergence_rtol is None:
                misfit_hist.append(relmisfit)
            if convergence_rtol is None and relmisfit < best_mis_freq:
                best_mis_freq = relmisfit; best_vel_freq = VEL.copy()
            if verbose:
                print(f"  f={f/1e6:.2f}MHz {'SoS+At' if updateAtten else 'SoS  '} "
                      f"it{len(misfit_hist):02d} misfit={relmisfit:.6f} "
                      f"SoS[{VEL.min():.0f},{VEL.max():.0f}] ({_t.time()-t0:.1f}s)")
            if callback: callback(len(misfit_hist), VEL, ATTEN, grad, search_dir)
        frequency_finished = _t.perf_counter()
        summary = dict(
            frequency_mhz=float(f / 1e6), evaluations=evaluations,
            maximum_iterations=int(nloc), stop_reason=stop_reason,
            best_relative_misfit=float(best_mis_freq))
        if convergence_rtol is not None:
            summary.update(
                best_iteration_in_frequency=best_iteration,
                seconds_in_frequency_at_best_map=best_frequency_seconds,
                cumulative_solver_seconds_at_best_map=best_cumulative_seconds,
                seconds_in_frequency_until_stop=frequency_finished - frequency_started,
                cumulative_solver_seconds_until_stop=frequency_finished - solver_started - diagnostic_overhead)
        if evaluate_last_update:
            summary['requested_parameter_updates'] = int(requested_updates)
            summary['best_update_index'] = int(best_iteration - 1)
        frequency_summary.append(summary)
        if convergence_rtol is not None:
            # Continue from the best measured RF fit at this frequency.
            VEL = best_vel_freq.copy()
            ATTEN = best_atten_freq.copy()
            SLOW = 1.0 / VEL + 1j * np.sign(sign_conv) * ATTEN / (2 * np.pi)
        if frequency_callback is not None:
            # Audits, plotting, GT metrics, and cache I/O must not inflate the
            # cumulative reconstruction time at subsequent frequencies.
            diagnostic_started = _t.perf_counter()
            frequency_callback(best_vel_freq.copy(), dict(summary))
            diagnostic_overhead += _t.perf_counter() - diagnostic_started
    # VEL_best = best iterate of the FINAL (highest) frequency: the principled
    # "keep the smallest misfit" — smallest within the highest frequency, NOT the
    # global min across frequencies (which would bias toward lower resolution).
    result = dict(VEL=best_vel_freq, VEL_last=VEL, ATTEN=ATTEN,
                snaps=snaps, misfit=misfit_hist, best_misfit_final_freq=best_mis_freq,
                evaluation_history=evaluation_history, frequency_summary=frequency_summary)
    if tangent:
        result['EOS_VEL'] = 1.0 / (1.0 / best_vel_freq - tangent * ATTEN / (2 * np.pi))
    return result
