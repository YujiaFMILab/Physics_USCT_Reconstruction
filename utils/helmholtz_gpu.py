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
GPU block-LU Helmholtz solver (torch port of Functions/decompBlockLU.cu +
applyBlockLU.cu).

The 9-point Helmholtz matrix in column-major order (flat index y + Ny*x) is
block-tridiagonal: Nx diagonal blocks of size Ny, where the D (diagonal), L
(sub) and U (super) blocks are themselves tridiagonal. Factorization computes
the dense Schur-complement inverses
    T_1 = D_1,   T_i = D_i - L_{i-1} T_{i-1}^{-1} U_{i-1},   invT_i = T_i^{-1}
(sequential over columns, each step one dense Ny x Ny inverse on GPU). A solve
is then two sweeps of small matmuls:
    forward:  z_1 = b_1,          z_i = b_i - L_{i-1} (invT_{i-1} z_{i-1})
    backward: x_N = invT_N z_N,   x_i = invT_i (z_i - U_i x_{i+1})
The adjoint solve H^H x = b reuses the SAME tables: the Schur complements of
H^H are exactly T_i^H, so invT'_i = invT_i^H — no refactorization.

Default dtype complex64 (same precision as the MATLAB CUDA mex, validated in
that pipeline); invT storage is Nx*Ny^2*8 bytes (~3.1 GB at 728^2).
"""
import numpy as np
import torch

from .helmholtz_fwi import build_helmholtz


def _extract_block_diagonals(H, Ny, Nx):
    """Vectorized extraction of the 9 block-diagonal bands from sparse H (COO).
    Returns dict of numpy arrays:
      Dd (Ny,Nx), Dl (Ny-1,Nx), Du (Ny-1,Nx)         diagonal blocks D_i
      Ld (Ny,Nx-1), Ll (Ny-1,Nx-1), Lu (Ny-1,Nx-1)   sub blocks L_i = block (i+1, i)
      Ud (Ny,Nx-1), Ul (Ny-1,Nx-1), Uu (Ny-1,Nx-1)   super blocks U_i = block (i, i+1)
    Band convention: d = main; l = sub (row y+1, col y); u = super (row y, col y+1).
    """
    Hc = H.tocoo()
    r, c, v = Hc.row, Hc.col, Hc.data
    xr, yr = r // Ny, r % Ny
    xc, yc = c // Ny, c % Ny
    out = {k: np.zeros(s, np.complex128) for k, s in [
        ('Dd', (Ny, Nx)), ('Dl', (Ny-1, Nx)), ('Du', (Ny-1, Nx)),
        ('Ld', (Ny, Nx-1)), ('Ll', (Ny-1, Nx-1)), ('Lu', (Ny-1, Nx-1)),
        ('Ud', (Ny, Nx-1)), ('Ul', (Ny-1, Nx-1)), ('Uu', (Ny-1, Nx-1))]}
    D = xr == xc; L = xr == xc + 1; U = xr == xc - 1
    m0 = yr == yc; ml = yr == yc + 1; mu = yr == yc - 1
    out['Dd'][yr[D & m0], xr[D & m0]] = v[D & m0]
    out['Dl'][yc[D & ml], xr[D & ml]] = v[D & ml]
    out['Du'][yr[D & mu], xr[D & mu]] = v[D & mu]
    out['Ld'][yr[L & m0], xc[L & m0]] = v[L & m0]
    out['Ll'][yc[L & ml], xc[L & ml]] = v[L & ml]
    out['Lu'][yr[L & mu], xc[L & mu]] = v[L & mu]
    out['Ud'][yr[U & m0], xr[U & m0]] = v[U & m0]
    out['Ul'][yc[U & ml], xr[U & ml]] = v[U & ml]
    out['Uu'][yr[U & mu], xr[U & mu]] = v[U & mu]
    return out


def _tri_mul(d, l, u, M):
    """(tridiagonal) @ M for dense M (Ny, K). d (Ny,), l (Ny-1,) sub, u (Ny-1,) super."""
    out = d[:, None] * M
    out[1:] += l[:, None] * M[:-1]
    out[:-1] += u[:, None] * M[1:]
    return out


def _tri_mul_b(d, l, u, M):
    """Batched (tridiagonal) @ M: d (F,Ny), l/u (F,Ny-1), M (F,Ny,K)."""
    out = d[:, :, None] * M
    out[:, 1:] += l[:, :, None] * M[:, :-1]
    out[:, :-1] += u[:, :, None] * M[:, 1:]
    return out


def _inv_rec(A, base=64):
    """Batched dense inverse via Schur-complement recursion (no pivoting):
    pure bmm down to <=base blocks (cuBLAS-batched inv_ex there). Faster than
    cuSOLVER's batched inverse at ~500^2 and CUDA-graph capturable end-to-end.
    Accuracy matches torch.linalg.inv to the condition-limited c64 level."""
    n = A.shape[-1]
    if n <= base:
        return torch.linalg.inv_ex(A, check_errors=False).inverse
    m = n // 2
    iA11 = _inv_rec(A[..., :m, :m], base)
    T = A[..., m:, :m] @ iA11
    S = A[..., m:, m:] - T @ A[..., :m, m:]
    iS = _inv_rec(S, base)
    B12 = iA11 @ A[..., :m, m:]
    X12 = -B12 @ iS
    X21 = -iS @ T
    X11 = iA11 - X12 @ T
    return torch.cat([torch.cat([X11, X12], -1), torch.cat([X21, iS], -1)], -2)


class HelmholtzGPU:
    """Drop-in Helmholtz solver with the same .solve API as helmholtz_fwi.Helmholtz,
    factorized and solved on GPU via block-tridiagonal LU."""

    def __init__(self, x, y, vel, atten, f, sign_conv=-1, a0=10.0, L_PML=9.0e-3,
                 device='cuda', dtype=torch.complex64):
        self.Nx, self.Ny = x.size, y.size
        self.f = f; self.device = device; self.dtype = dtype
        H, C, V = build_helmholtz(x, y, vel, atten, f, sign_conv, a0, L_PML)
        self.C, self.V = C, V
        bd = _extract_block_diagonals(H, self.Ny, self.Nx)
        t = {k: torch.from_numpy(a).to(device=device, dtype=dtype) for k, a in bd.items()}
        self._bands = t
        self._factor()

    @torch.no_grad()
    def _factor(self):
        Ny, Nx = self.Ny, self.Nx
        t = self._bands
        invT = torch.empty(Nx, Ny, Ny, device=self.device, dtype=self.dtype)
        def denseD(i):
            Dm = torch.diag(t['Dd'][:, i])
            Dm += torch.diag(t['Dl'][:, i], -1) + torch.diag(t['Du'][:, i], 1)
            return Dm
        invT[0] = torch.linalg.inv(denseD(0))
        for i in range(1, Nx):
            M = invT[i-1]
            LM = _tri_mul(t['Ld'][:, i-1], t['Ll'][:, i-1], t['Lu'][:, i-1], M)
            # S = LM @ U_{i-1}: right-multiply dense by tridiagonal
            S = LM * t['Ud'][None, :, i-1]
            S[:, 1:] += LM[:, :-1] * t['Uu'][None, :, i-1]
            S[:, :-1] += LM[:, 1:] * t['Ul'][None, :, i-1]
            invT[i] = torch.linalg.inv(denseD(i) - S)
        self.invT = invT

    @torch.no_grad()
    def solve_flat(self, B, adjoint=False):
        """B: (Ny*Nx, K) complex numpy or torch, column-major flat (y fastest).
        Returns torch (Ny*Nx, K) on GPU."""
        Ny, Nx = self.Ny, self.Nx
        t = self._bands
        if not torch.is_tensor(B):
            B = torch.from_numpy(np.ascontiguousarray(B))
        B = B.to(device=self.device, dtype=self.dtype)
        K = B.shape[1]
        b = B.reshape(Nx, Ny, K)                        # block i = b[i]
        z = torch.empty_like(b)
        x_ = torch.empty_like(b)
        if not adjoint:
            iT = lambda i: self.invT[i]
            Lb = lambda i, v: _tri_mul(t['Ld'][:, i], t['Ll'][:, i], t['Lu'][:, i], v)
            Ub = lambda i, v: _tri_mul(t['Ud'][:, i], t['Ul'][:, i], t['Uu'][:, i], v)
        else:
            # H^H blocks: D'_i = D_i^H, sub L'_i = U_i^H, super U'_i = L_i^H;
            # Schur complements T'_i = T_i^H -> invT'_i = invT_i^H.
            iT = lambda i: self.invT[i].conj().T
            Lb = lambda i, v: _tri_mul(t['Ud'][:, i].conj(), t['Uu'][:, i].conj(),
                                       t['Ul'][:, i].conj(), v)
            Ub = lambda i, v: _tri_mul(t['Ld'][:, i].conj(), t['Lu'][:, i].conj(),
                                       t['Ll'][:, i].conj(), v)
        z[0] = b[0]
        for i in range(1, Nx):
            z[i] = b[i] - Lb(i-1, iT(i-1) @ z[i-1])
        x_[Nx-1] = iT(Nx-1) @ z[Nx-1]
        for i in range(Nx-2, -1, -1):
            x_[i] = iT(i) @ (z[i] - Ub(i, x_[i+1]))
        return x_.reshape(Nx*Ny, K)

    @torch.no_grad()
    def solve(self, src, adjoint=False, want_virt=False):
        """Same API as helmholtz_fwi.Helmholtz.solve: src (Ny,Nx,K) -> numpy arrays."""
        Ny, Nx = self.Ny, self.Nx
        K = src.shape[2]
        B = src.reshape(Ny*Nx, K, order='F')
        U = self.solve_flat(B, adjoint=adjoint).cpu().numpy().astype(np.complex128)
        wv = U.reshape(Ny, Nx, K, order='F')
        if want_virt:
            vm = (8 * np.pi**2 * self.f**2) * (self.C / self.V)
            return wv, vm[:, :, None] * wv
        return wv


class BandAssembler:
    """Direct GPU assembly of the 9 block-diagonal bands for one (grid, freq).

    The PML arrays A, B, C are model-independent: computed once (numpy, exact
    port of build_helmholtz) and cached on GPU. Per slice, the bands are pure
    elementwise expressions of C*k2 and scalars (b,d,e) — a few ms on GPU,
    replacing ~0.3 s of scipy sparse assembly + COO band extraction per freq."""

    def __init__(self, x, y, f, sign_conv=-1, a0=10.0, L_PML=9.0e-3, device='cuda'):
        from .helmholtz_fwi import stencil_opt_params
        self.f, self.sign = f, sign_conv
        self.Nx, self.Ny = x.size, y.size
        self.h = float(np.mean(np.diff(x))); self.g = float(np.mean(np.diff(y))/self.h)
        self.device = device
        self._sop = stencil_opt_params
        xmin, xmax = x.min(), x.max(); ymin, ymax = y.min(), y.max()
        xe = np.linspace(xmin, xmax, 2*(self.Nx-1)+1)
        ye = np.linspace(ymin, ymax, 2*(self.Ny-1)+1)
        Xe, Ye = np.meshgrid(xe, ye)
        xctr = (xmin+xmax)/2; xspan = (xmax-xmin)/2
        yctr = (ymin+ymax)/2; yspan = (ymax-ymin)/2
        sx = 2*np.pi*a0*f*(np.maximum(np.abs(Xe-xctr)-xspan+L_PML, 0)/L_PML)**2
        sy = 2*np.pi*a0*f*(np.maximum(np.abs(Ye-yctr)-yspan+L_PML, 0)/L_PML)**2
        ex = 1 + 1j*sx*np.sign(sign_conv)/(2*np.pi*f)
        ey = 1 + 1j*sy*np.sign(sign_conv)/(2*np.pi*f)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.A = t((ey/ex)[0::2, 1::2])          # (Ny, Nx-1) complex128
        self.B = t((ex/ey)[1::2, 0::2])          # (Ny-1, Nx)
        self.Cp = t((ex*ey)[0::2, 0::2])         # (Ny, Nx)

    @torch.no_grad()
    def bands(self, vel_t, atten_t=None):
        """vel_t: (Ny,Nx) torch float/double on GPU. Returns (bands dict complex128,
        vm flat (N^2,) complex128) matching build_helmholtz + _extract_block_diagonals."""
        Ny, Nx, h, g, f = self.Ny, self.Nx, self.h, self.g, self.f
        vel = vel_t.to(torch.float64)
        if atten_t is None:
            V = vel.to(torch.complex128)
        else:
            SI = atten_t.to(torch.float64)/(2*np.pi)
            V = 1.0/(1.0/vel + 1j*SI*np.sign(self.sign))
        k2 = (2*np.pi*f/V)**2
        b, d, e = self._sop(vel.min().item(), vel.max().item(), f, h, g)
        h2 = h*h; g2 = g*g
        A, B, C = self.A, self.B, self.Cp
        Ck2 = C*k2
        yi, xi = slice(1, Ny-1), slice(1, Nx-1)                     # interior rows
        Y0, Ym, Yp = slice(1, Ny-1), slice(0, Ny-2), slice(2, Ny)   # y, y-1, y+1
        X0, Xm, Xp = slice(1, Nx-1), slice(0, Nx-2), slice(2, Nx)   # x, x-1, x+1
        # A[y+dy, x+dx] uses column index x+dx in (Ny,Nx-1); B[y+dy, x+dx] row y+dy in (Ny-1,Nx)
        ctr = (1-d-e)*Ck2[Y0, X0] - b*(A[Y0, X0] + A[Y0, Xm] + (B[Y0, X0] + B[Ym, X0])/g2)/h2
        left = (b*A[Y0, Xm] - ((1-b)/2)*(B[Y0, Xm] + B[Ym, Xm])/g2)/h2 + (d/4)*Ck2[Y0, Xm]
        right = (b*A[Y0, X0] - ((1-b)/2)*(B[Y0, Xp] + B[Ym, Xp])/g2)/h2 + (d/4)*Ck2[Y0, Xp]
        down = (b*B[Ym, X0]/g2 - ((1-b)/2)*(A[Ym, X0] + A[Ym, Xm]))/h2 + (d/4)*Ck2[Ym, X0]
        up = (b*B[Y0, X0]/g2 - ((1-b)/2)*(A[Yp, X0] + A[Yp, Xm]))/h2 + (d/4)*Ck2[Yp, X0]
        bl = ((1-b)/2)*(A[Ym, Xm] + B[Ym, Xm]/g2)/h2 + (e/4)*Ck2[Ym, Xm]
        br = ((1-b)/2)*(A[Ym, X0] + B[Ym, Xp]/g2)/h2 + (e/4)*Ck2[Ym, Xp]
        tl = ((1-b)/2)*(A[Yp, Xm] + B[Y0, Xm]/g2)/h2 + (e/4)*Ck2[Yp, Xm]
        tr = ((1-b)/2)*(A[Yp, X0] + B[Y0, Xp]/g2)/h2 + (e/4)*Ck2[Yp, Xp]
        z = lambda s: torch.zeros(s, dtype=torch.complex128, device=self.device)
        bd = {'Dd': torch.ones((Ny, Nx), dtype=torch.complex128, device=self.device),
              'Dl': z((Ny-1, Nx)), 'Du': z((Ny-1, Nx)),
              'Ld': z((Ny, Nx-1)), 'Ll': z((Ny-1, Nx-1)), 'Lu': z((Ny-1, Nx-1)),
              'Ud': z((Ny, Nx-1)), 'Ul': z((Ny-1, Nx-1)), 'Uu': z((Ny-1, Nx-1))}
        bd['Dd'][yi, xi] = ctr
        bd['Du'][1:Ny-1, 1:Nx-1] = up
        bd['Dl'][0:Ny-2, 1:Nx-1] = down
        bd['Ld'][1:Ny-1, 0:Nx-2] = left
        bd['Ll'][0:Ny-2, 0:Nx-2] = bl
        bd['Lu'][1:Ny-1, 0:Nx-2] = tl
        bd['Ud'][1:Ny-1, 1:Nx-1] = right
        bd['Ul'][0:Ny-2, 1:Nx-1] = br
        bd['Uu'][1:Ny-1, 1:Nx-1] = tr
        vm = ((8*np.pi**2*f**2)*(C/V)).t().reshape(-1)              # flat, y fastest
        return bd, vm


class HelmholtzGPUMulti:
    """F Helmholtz operators (same grid/model, different frequencies) factorized
    and solved TOGETHER: every per-block step (dense inverse, matmul, band mul)
    is batched over the frequency axis, cutting the launch-bound sequential
    sweeps ~F x. invT storage is F*Nx*Ny^2*8 bytes (~2.7 GB for 3 x 481^2).

    Pass `assemblers` (list of BandAssembler, one per freq) to build the bands
    directly on GPU (~ms) instead of scipy sparse assembly (~0.3 s/freq)."""

    def __init__(self, x, y, vel, atten, freqs, sign_conv=-1, a0=10.0, L_PML=9.0e-3,
                 device='cuda', dtype=torch.complex64, assemblers=None):
        self.Nx, self.Ny = x.size, y.size
        self.freqs = np.asarray(freqs, float)
        self.F = self.freqs.size
        self.device, self.dtype = device, dtype
        if assemblers is not None:
            vel_t = vel if torch.is_tensor(vel) else torch.from_numpy(np.ascontiguousarray(vel)).to(device)
            at_t = None
            if atten is not None and (torch.is_tensor(atten) or np.any(atten)):
                at_t = atten if torch.is_tensor(atten) else torch.from_numpy(np.ascontiguousarray(atten)).to(device)
            allb, vms = [], []
            if at_t is not None and at_t.ndim not in (2, 3):
                raise ValueError(f'atten must be (Ny,Nx) or (F,Ny,Nx), got {tuple(at_t.shape)}')
            if at_t is not None and at_t.ndim == 3 and at_t.shape[0] != self.F:
                raise ValueError(f'frequency-dependent atten has {at_t.shape[0]} maps, expected {self.F}')
            for fi, asm in enumerate(assemblers):
                atten_f = at_t[fi] if at_t is not None and at_t.ndim == 3 else at_t
                bd, vm = asm.bands(vel_t, atten_f)
                allb.append(bd); vms.append(vm)
            self._bands = {k: torch.stack([bd[k] for bd in allb]).to(dtype).contiguous() for k in allb[0]}
            self.vm = torch.stack(vms).to(dtype)
            self._assemblers = assemblers
        else:
            from concurrent.futures import ThreadPoolExecutor
            def one(f):
                H, C, V = build_helmholtz(x, y, vel, atten, f, sign_conv, a0, L_PML)
                return _extract_block_diagonals(H, self.Ny, self.Nx), C, V
            with ThreadPoolExecutor(self.F) as pool:
                res = list(pool.map(one, self.freqs))
            self.C = [r[1] for r in res]; self.V = [r[2] for r in res]
            self._bands = {k: torch.from_numpy(np.stack([r[0][k] for r in res]))
                                 .to(device=device, dtype=dtype) for k in res[0][0]}
            # virtual-source multiplier per freq, flat (y fastest), on GPU
            self.vm = torch.from_numpy(np.stack(
                [(8*np.pi**2*f**2) * (self.C[i]/self.V[i]).ravel(order='F')
                 for i, f in enumerate(self.freqs)])).to(device=device, dtype=dtype)
        self._factor()

    @torch.no_grad()
    def _factor(self):
        F, Ny, Nx = self.F, self.Ny, self.Nx
        t = self._bands
        if not hasattr(self, 'invT'):
            self.invT = torch.empty(Nx, F, Ny, Ny, device=self.device, dtype=self.dtype)
        invT = self.invT
        def inv(A):
            # Diagonally equilibrated Schur-recursion inverse: the blocks mix O(1)
            # boundary rows with O(1e9) interior rows; scaling to unit diagonal
            # keeps the pivot-free recursion stable. All bmm/elementwise ops ->
            # CUDA-graph capturable. NOTE: the mid-domain blocks are condition-
            # limited at c64, so features carry this solver's numerical
            # fingerprint — nets consuming them must train on THESE numerics.
            d = A.diagonal(dim1=-2, dim2=-1)
            r = (d.abs() + 1e-30).rsqrt().to(A.dtype)
            At = A * r[..., :, None] * r[..., None, :]
            return _inv_rec(At) * r[..., :, None] * r[..., None, :]
        def denseD(i):
            D = torch.diag_embed(t['Dd'][:, :, i])
            D += torch.diag_embed(t['Dl'][:, :, i], offset=-1)
            D += torch.diag_embed(t['Du'][:, :, i], offset=1)
            return D
        invT[0] = inv(denseD(0))
        for i in range(1, Nx):
            M = invT[i-1]                                            # (F,Ny,Ny)
            LM = _tri_mul_b(t['Ld'][:, :, i-1], t['Ll'][:, :, i-1], t['Lu'][:, :, i-1], M)
            S = LM * t['Ud'][:, None, :, i-1]
            S[:, :, 1:] += LM[:, :, :-1] * t['Uu'][:, None, :, i-1]
            S[:, :, :-1] += LM[:, :, 1:] * t['Ul'][:, None, :, i-1]
            invT[i] = inv(denseD(i) - S)

    # ---------------------------------------------------------- persistent mode
    @torch.no_grad()
    def refactor(self, vel, atten=None, assemblers=None):
        """Re-assemble bands for a NEW model IN-PLACE (same buffers) and refactor.
        Keeps all tensor addresses stable so captured CUDA graphs stay valid.

        ``atten`` may be one ``(Ny,Nx)`` imaginary-slowness map shared by all
        frequencies or ``(F,Ny,Nx)`` for a power-law attenuation model.
        """
        asm = assemblers or self._assemblers
        vel_t = vel if torch.is_tensor(vel) else torch.from_numpy(np.ascontiguousarray(vel)).to(self.device)
        at_t = None
        if atten is not None:
            at_t = atten if torch.is_tensor(atten) else torch.from_numpy(np.ascontiguousarray(atten)).to(self.device)
            if at_t.ndim not in (2, 3):
                raise ValueError(f'atten must be (Ny,Nx) or (F,Ny,Nx), got {tuple(at_t.shape)}')
            if at_t.ndim == 3 and at_t.shape[0] != self.F:
                raise ValueError(f'frequency-dependent atten has {at_t.shape[0]} maps, expected {self.F}')
        for fi, a in enumerate(asm):
            atten_f = at_t[fi] if at_t is not None and at_t.ndim == 3 else at_t
            bd, vm = a.bands(vel_t, atten_f)
            for k in self._bands:
                self._bands[k][fi].copy_(bd[k].to(self.dtype))
            self.vm[fi].copy_(vm.to(self.dtype))
        self._assemblers = asm
        if getattr(self, '_gf', None) is not None:
            self._gf.replay()
        else:
            self._factor()

    @torch.no_grad()
    def enable_graphs(self, K=64, graph_factor=False):
        """Capture the factor loop and both solve sweeps as CUDA graphs.
        Call once after construction; then use refactor() + solve_flat() as
        usual — sweeps replay at pure-kernel cost. Requires persistent buffers."""
        F, Ny, Nx = self.F, self.Ny, self.Nx
        self._sb = torch.zeros(F, Nx, Ny, K, device=self.device, dtype=self.dtype)  # static b
        self._sz = torch.zeros_like(self._sb)
        self._sx = torch.zeros_like(self._sb)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                      # warmup (allocator state)
            self._sweep(adjoint=False); self._sweep(adjoint=True)
            if graph_factor: self._factor()
        torch.cuda.current_stream().wait_stream(s)
        self._g = {}
        for adj in (False, True):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._sweep(adjoint=adj)
            self._g[adj] = g
        self._gf = None
        if graph_factor:
            try:
                gf = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gf):
                    self._factor()
                self._gf = gf
                gf.replay()                              # restore valid factorization
            except Exception as e:
                print(f'[HelmholtzGPUMulti] factor graph capture failed ({e}); factor stays eager')
                self._factor()

    @torch.no_grad()
    def _sweep(self, adjoint):
        """One forward+backward substitution pass on the static buffers."""
        Nx = self.Nx
        t = self._bands
        b, z, x_ = self._sb, self._sz, self._sx
        if not adjoint:
            iT = lambda i: self.invT[i]
            Lb = lambda i, v: _tri_mul_b(t['Ld'][:, :, i], t['Ll'][:, :, i], t['Lu'][:, :, i], v)
            Ub = lambda i, v: _tri_mul_b(t['Ud'][:, :, i], t['Ul'][:, :, i], t['Uu'][:, :, i], v)
        else:
            iT = lambda i: self.invT[i].conj().transpose(-2, -1)
            Lb = lambda i, v: _tri_mul_b(t['Ud'][:, :, i].conj(), t['Uu'][:, :, i].conj(),
                                         t['Ul'][:, :, i].conj(), v)
            Ub = lambda i, v: _tri_mul_b(t['Ld'][:, :, i].conj(), t['Lu'][:, :, i].conj(),
                                         t['Ll'][:, :, i].conj(), v)
        z[:, 0] = b[:, 0]
        for i in range(1, Nx):
            z[:, i] = b[:, i] - Lb(i-1, torch.bmm(iT(i-1), z[:, i-1]))
        x_[:, Nx-1] = torch.bmm(iT(Nx-1), z[:, Nx-1])
        for i in range(Nx-2, -1, -1):
            x_[:, i] = torch.bmm(iT(i), z[:, i] - Ub(i, x_[:, i+1]))

    @torch.no_grad()
    def solve_graphed(self, B, adjoint=False):
        """B (F, Ny*Nx, K) — solve via captured graph. Returns a fresh tensor."""
        F, Ny, Nx = self.F, self.Ny, self.Nx
        if not torch.is_tensor(B):
            B = torch.from_numpy(np.ascontiguousarray(B))
        self._sb.copy_(B.to(device=self.device, dtype=self.dtype).reshape(F, Nx, Ny, -1))
        self._g[adjoint].replay()
        return self._sx.reshape(F, Nx*Ny, -1).clone()

    @torch.no_grad()
    def solve_flat(self, B, adjoint=False):
        """B (F, Ny*Nx, K) torch/numpy, column-major flat rows (y fastest).
        Returns torch (F, Ny*Nx, K) on GPU."""
        F, Ny, Nx = self.F, self.Ny, self.Nx
        t = self._bands
        if not torch.is_tensor(B):
            B = torch.from_numpy(np.ascontiguousarray(B))
        B = B.to(device=self.device, dtype=self.dtype)
        K = B.shape[-1]
        b = B.reshape(F, Nx, Ny, K)
        z = torch.empty(F, Nx, Ny, K, device=self.device, dtype=self.dtype)
        x_ = torch.empty_like(z)
        if not adjoint:
            iT = lambda i: self.invT[i]
            Lb = lambda i, v: _tri_mul_b(t['Ld'][:, :, i], t['Ll'][:, :, i], t['Lu'][:, :, i], v)
            Ub = lambda i, v: _tri_mul_b(t['Ud'][:, :, i], t['Ul'][:, :, i], t['Uu'][:, :, i], v)
        else:
            iT = lambda i: self.invT[i].conj().transpose(-2, -1)
            Lb = lambda i, v: _tri_mul_b(t['Ud'][:, :, i].conj(), t['Uu'][:, :, i].conj(),
                                         t['Ul'][:, :, i].conj(), v)
            Ub = lambda i, v: _tri_mul_b(t['Ld'][:, :, i].conj(), t['Lu'][:, :, i].conj(),
                                         t['Ll'][:, :, i].conj(), v)
        z[:, 0] = b[:, 0]
        for i in range(1, Nx):
            z[:, i] = b[:, i] - Lb(i-1, torch.bmm(iT(i-1), z[:, i-1]))
        x_[:, Nx-1] = torch.bmm(iT(Nx-1), z[:, Nx-1])
        for i in range(Nx-2, -1, -1):
            x_[:, i] = torch.bmm(iT(i), z[:, i] - Ub(i, x_[:, i+1]))
        return x_.reshape(F, Nx*Ny, K)
