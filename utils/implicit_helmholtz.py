# SPDX-License-Identifier: MIT
# Local modifications: USCT Reconstruction contributors; see README.md.
"""Memory-bounded implicit VJP for the paper's seed-dependent Helmholtz solver.

The forward uses the established complex64 CUDA-graph solver. Backward solves
the opposite (adjoint) system and differentiates a nine-point-stencil bilinear
form, without recording the block-LU factorization. This module is opt-in and
does not change the established feature generator.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import bp_features as physics


def embed_seed_torch(seed: torch.Tensor, grid: np.ndarray) -> torch.Tensor:
    """Differentiable counterpart of SeedBackprojector._embed."""
    if seed.shape != (physics.NPIX, physics.NPIX):
        raise ValueError(f"Expected {(physics.NPIX, physics.NPIX)}, got {tuple(seed.shape)}")
    source = np.asarray(grid, dtype=np.float64)
    coord = (physics.x - source[0]) / (source[1] - source[0])
    normalized = torch.as_tensor(2 * coord / (seed.shape[0] - 1) - 1,
                                  device=seed.device, dtype=seed.dtype)
    row, col = torch.meshgrid(normalized, normalized, indexing="ij")
    sampling = torch.stack((col, row), -1)[None]
    deviation = seed[None, None] - physics.C_WATER
    embedded = F.grid_sample(deviation, sampling, mode="bilinear",
                             padding_mode="zeros", align_corners=True)[0, 0]
    # scipy.ndimage.map_coordinates(mode='constant') returns cval for any
    # out-of-domain coordinate, while grid_sample blends over one pixel.
    in_source = (coord >= 0) & (coord <= seed.shape[0] - 1)
    valid = torch.as_tensor(np.outer(in_source, in_source), device=seed.device)
    # Keep the radial comparison in float64: at exact 65-mm boundary pixels,
    # rounding the radius to float32 changes the strict legacy >FOV/2 mask.
    in_fov = torch.as_tensor(
        np.sqrt(np.add.outer(physics.y**2, physics.x**2)) <= physics.FOV / 2,
        device=seed.device)
    return torch.where(in_fov & valid,
                       embedded + physics.C_WATER,
                       torch.as_tensor(physics.C_WATER, device=seed.device,
                                       dtype=seed.dtype))


def _stencil_coefficients(vel: torch.Tensor, assembler) -> tuple:
    """Torch equivalent of stencil_opt_params, including min/max dependence."""
    f, h, g = assembler.f, assembler.h, assembler.g
    minimum, maximum = vel.min(), vel.max()
    Gmin, Gmax = minimum / (f * h), maximum / (f * h)
    m = torch.arange(100, device=vel.device, dtype=torch.float64)
    n = torch.arange(10, device=vel.device, dtype=torch.float64)
    theta = m * np.pi / (4 * 99)
    G = 1.0 / (1.0 / Gmax + (n / 9) * (1.0 / Gmin - 1.0 / Gmax))
    GG, TH = torch.meshgrid(G, theta, indexing="ij")
    P = torch.cos(g * 2 * np.pi * torch.cos(TH) / GG)
    Q = torch.cos(2 * np.pi * torch.sin(TH) / GG)
    S1 = (1 + 1 / g**2) * GG.square() * (1 - P - Q + P * Q)
    S2 = np.pi**2 * (2 - P - Q)
    S3 = 2 * np.pi**2 * (1 - P * Q)
    S4 = 2 * np.pi**2 + GG.square() * ((1 + 1 / g**2) * P * Q - P - Q / g**2)
    b = 5.0 / 6.0
    A = torch.stack((S2.reshape(-1), S3.reshape(-1)), 1)
    y = (S4 - b * S1).reshape(-1)
    d, e = torch.linalg.solve(A.T @ A, A.T @ y).unbind()
    return b, d, e


def _differentiable_bands(vel: torch.Tensor, assembler) -> dict:
    """Same nine bands as BandAssembler.bands, with a Torch SoS graph."""
    Ny, Nx, h, g, f = assembler.Ny, assembler.Nx, assembler.h, assembler.g, assembler.f
    v = vel.to(torch.float64)
    k2 = (2 * np.pi * f / v).square().to(torch.complex128)
    b, d, e = _stencil_coefficients(v, assembler)
    h2, g2 = h * h, g * g
    A, B, C = assembler.A, assembler.B, assembler.Cp
    Ck2 = C * k2
    Y0, Ym, Yp = slice(1, Ny - 1), slice(0, Ny - 2), slice(2, Ny)
    X0, Xm, Xp = slice(1, Nx - 1), slice(0, Nx - 2), slice(2, Nx)
    ctr = ((1 - d - e) * Ck2[Y0, X0]
           - b * (A[Y0, X0] + A[Y0, Xm] + (B[Y0, X0] + B[Ym, X0]) / g2) / h2)
    left = ((b * A[Y0, Xm] - ((1 - b) / 2) * (B[Y0, Xm] + B[Ym, Xm]) / g2) / h2
            + (d / 4) * Ck2[Y0, Xm])
    right = ((b * A[Y0, X0] - ((1 - b) / 2) * (B[Y0, Xp] + B[Ym, Xp]) / g2) / h2
             + (d / 4) * Ck2[Y0, Xp])
    down = ((b * B[Ym, X0] / g2 - ((1 - b) / 2) * (A[Ym, X0] + A[Ym, Xm])) / h2
            + (d / 4) * Ck2[Ym, X0])
    up = ((b * B[Y0, X0] / g2 - ((1 - b) / 2) * (A[Yp, X0] + A[Yp, Xm])) / h2
          + (d / 4) * Ck2[Yp, X0])
    bl = (((1 - b) / 2) * (A[Ym, Xm] + B[Ym, Xm] / g2) / h2
          + (e / 4) * Ck2[Ym, Xm])
    br = (((1 - b) / 2) * (A[Ym, X0] + B[Ym, Xp] / g2) / h2
          + (e / 4) * Ck2[Ym, Xp])
    tl = (((1 - b) / 2) * (A[Yp, Xm] + B[Y0, Xm] / g2) / h2
          + (e / 4) * Ck2[Yp, Xm])
    tr = (((1 - b) / 2) * (A[Yp, X0] + B[Y0, Xp] / g2) / h2
          + (e / 4) * Ck2[Yp, Xp])
    z = lambda shape: torch.zeros(shape, dtype=torch.complex128, device=vel.device)
    bands = {"Dd": torch.ones((Ny, Nx), dtype=torch.complex128, device=vel.device),
             "Dl": z((Ny - 1, Nx)), "Du": z((Ny - 1, Nx)),
             "Ld": z((Ny, Nx - 1)), "Ll": z((Ny - 1, Nx - 1)),
             "Lu": z((Ny - 1, Nx - 1)), "Ud": z((Ny, Nx - 1)),
             "Ul": z((Ny - 1, Nx - 1)), "Uu": z((Ny - 1, Nx - 1))}
    bands["Dd"][Y0, X0] = ctr
    bands["Du"][1:Ny - 1, 1:Nx - 1] = up
    bands["Dl"][0:Ny - 2, 1:Nx - 1] = down
    bands["Ld"][1:Ny - 1, 0:Nx - 2] = left
    bands["Ll"][0:Ny - 2, 0:Nx - 2] = bl
    bands["Lu"][1:Ny - 1, 0:Nx - 2] = tl
    bands["Ud"][1:Ny - 1, 1:Nx - 1] = right
    bands["Ul"][0:Ny - 2, 1:Nx - 1] = br
    bands["Uu"][1:Ny - 1, 1:Nx - 1] = tr
    return {key: value.to(torch.complex64) for key, value in bands.items()}


def _bilinear_form(bands: dict, left: torch.Tensor,
                   right: torch.Tensor) -> torch.Tensor:
    """Real part of left^H H right without building a dense matrix or field."""
    Freq, Ny, Nx = left.shape[0], bands["Dd"].shape[1], bands["Dd"].shape[2]
    L = left.reshape(Freq, Nx, Ny, -1)
    R = right.reshape(Freq, Nx, Ny, -1)
    band = lambda key: bands[key].transpose(1, 2)
    terms = (
        ((L.conj() * R).sum(-1) * band("Dd")).sum(),
        ((L[:, :, 1:].conj() * R[:, :, :-1]).sum(-1) * band("Dl")).sum(),
        ((L[:, :, :-1].conj() * R[:, :, 1:]).sum(-1) * band("Du")).sum(),
        ((L[:, 1:].conj() * R[:, :-1]).sum(-1) * band("Ld")).sum(),
        ((L[:, 1:, 1:].conj() * R[:, :-1, :-1]).sum(-1) * band("Ll")).sum(),
        ((L[:, 1:, :-1].conj() * R[:, :-1, 1:]).sum(-1) * band("Lu")).sum(),
        ((L[:, :-1].conj() * R[:, 1:]).sum(-1) * band("Ud")).sum(),
        ((L[:, :-1, 1:].conj() * R[:, 1:, :-1]).sum(-1) * band("Ul")).sum(),
        ((L[:, :-1, :-1].conj() * R[:, 1:, 1:]).sum(-1) * band("Uu")).sum(),
    )
    return torch.stack(terms).sum().real


class _ImplicitSolve(torch.autograd.Function):
    """Solve with an implicit SoS VJP, including an adjoint-solve variant."""

    @staticmethod
    def forward(ctx, velocity: torch.Tensor, rhs: torch.Tensor, op,
                assemblers: tuple, adjoint: bool) -> torch.Tensor:
        op.refactor(velocity.detach())
        solution = op.solve_graphed(rhs.detach(), adjoint=adjoint)
        ctx.op, ctx.assemblers, ctx.adjoint = op, assemblers, adjoint
        ctx.save_for_backward(velocity.detach(), solution.detach())
        return solution

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        velocity, solution = ctx.saved_tensors
        ctx.op.refactor(velocity)
        grad_rhs = ctx.op.solve_graphed(grad_output.contiguous(),
                                        adjoint=not ctx.adjoint)
        grad_velocity = None
        if ctx.needs_input_grad[0]:
            with torch.enable_grad():
                seed = velocity.detach().requires_grad_(True)
                per_frequency = [_differentiable_bands(seed, assembler)
                                 for assembler in ctx.assemblers]
                bands = {name: torch.stack([item[name] for item in per_frequency])
                    for name in ("Dd", "Dl", "Du", "Ld", "Ll", "Lu",
                                 "Ud", "Ul", "Uu")}
                if ctx.adjoint:
                    scalar = _bilinear_form(bands, solution, grad_rhs)
                else:
                    scalar = _bilinear_form(bands, grad_rhs, solution)
                grad_velocity = -torch.autograd.grad(scalar, seed)[0]
        return grad_velocity, grad_rhs, None, None, None


def solve(op, assemblers: tuple, velocity: torch.Tensor,
          rhs: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
    return _ImplicitSolve.apply(velocity, rhs, op, assemblers, adjoint)


def virtual_multiplier(velocity: torch.Tensor, assemblers: tuple) -> torch.Tensor:
    """Differentiable (F,P) virtual-source coefficient, y-fastest flattening."""
    values = []
    for assembler in assemblers:
        factor = 8 * np.pi**2 * assembler.f**2
        values.append((factor * (assembler.Cp / velocity.to(torch.float64)))
                      .T.reshape(-1).to(torch.complex64))
    return torch.stack(values)


def complex_backprojection(backprojector, velocity: torch.Tensor,
                           receiver_data: torch.Tensor) -> torch.Tensor:
    """Complex Round-1/2 FWI field with SoS and receiver-data VJPs.

    velocity is the embedded 481x481 physical SoS map. receiver_data follows
    the paper's (64,256,F) complex64 convention. Filtering and resampling are
    left to the caller so the established feature ordering remains explicit.
    """
    op = backprojector._persistent_op()
    assemblers = tuple(backprojector.assemblers)
    if tuple(receiver_data.shape) != (64, 256, op.F):
        raise ValueError(f"Bad receiver data shape {tuple(receiver_data.shape)}")
    wave = solve(op, assemblers, velocity,
                 backprojector.src_flat[None].expand(op.F, -1, -1))
    simulated = wave[:, backprojector.fl, :].permute(0, 2, 1)
    data = receiver_data.permute(2, 0, 1).contiguous()
    weights = backprojector.W[None]
    scale = (simulated.conj() * data * weights).sum(-1) / (
        (simulated.conj() * simulated * weights).sum(-1).real + 1e-30)
    residual = (scale[:, :, None] * simulated - data) * weights
    adjoint_source = torch.zeros_like(wave)
    adjoint_source[:, backprojector.fl, :] = residual.permute(0, 2, 1)
    adjoint_wave = solve(op, assemblers, velocity, adjoint_source, adjoint=True)
    virtual = virtual_multiplier(velocity, assemblers)[:, :, None] * wave
    field = -(torch.conj(scale[:, None, :] * virtual) * adjoint_wave).sum(-1)
    return field.reshape(op.F, physics.N, physics.N).transpose(1, 2)


def feature_stack(backprojector, field: torch.Tensor) -> torch.Tensor:
    """Legacy 12-channel low-pass/FOV stack from a complex FWI field."""
    count = field.shape[0]
    channels = torch.stack([field.real, field.imag, field.abs()], 1).to(torch.float64)
    target_grid = np.linspace(-physics.FOV / 2, physics.FOV / 2, physics.NPIX)
    source_index = (target_grid - physics.x[0]) / (physics.x[1] - physics.x[0])
    normalized = torch.as_tensor(2 * source_index / (physics.N - 1) - 1,
                                  device=field.device, dtype=torch.float32)
    row, col = torch.meshgrid(normalized, normalized, indexing="ij")
    sampling = torch.stack([col, row], -1)[None]
    banks = []
    for cutoff in (250.0, 500.0):
        filtered = backprojector._lowpass_gpu(
            channels.reshape(count * 3, physics.N, physics.N), cutoff, 8).float()
        sampled = F.grid_sample(filtered[:, None],
                                sampling.expand(count * 3, -1, -1, -1),
                                mode="bilinear", padding_mode="border",
                                align_corners=True)[:, 0]
        banks.append(sampled.reshape(count, 3, 256, 256))
    return torch.cat(banks, 0).reshape(12, 256, 256)


def normalized_selected(stack: torch.Tensor, indices) -> torch.Tensor:
    """Match NumPy's per-channel population standard deviation."""
    selected = stack[indices]
    deviation = selected.flatten(1).std(1, correction=0)
    if not torch.isfinite(deviation).all() or (deviation <= 1e-12).any():
        raise FloatingPointError("Degenerate physics feature channel")
    return selected / deviation[:, None, None]
