# SPDX-License-Identifier: MIT
# Local modifications: USCT Reconstruction contributors; see README.md.
"""Differentiable full-acquisition translated RF -> receiver-data extraction.

Matches the float32 splice and complex128 windowed DTFT in
generate_translated_3d_round1_impl.py. The 1% outlier selection is a hard,
piecewise-constant mask, just as in the production extractor. Translator
activation checkpointing keeps a 63-transmitter acquisition memory-bounded.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import bp_features as physics
from .translation import DECIMATED_T0, DECIMATED_T1


def translated_receiver_data(model, x3: torch.Tensor, keep: np.ndarray,
                             normalized_decimated_rf: torch.Tensor,
                             decimated_time: np.ndarray, *, batch_size: int = 4,
                             activation_checkpoint: bool = True) -> torch.Tensor:
    """Return receiver data and translated RF, differentiable to all kept lines.

    x3 has (K,1,256,448), float32. normalized_decimated_rf is the complete
    (1081,256,64) float32 3D acquisition divided by its fixed s3 scale.
    """
    if x3.dtype != torch.float32 or normalized_decimated_rf.dtype != torch.float32:
        raise TypeError("RF must remain float32")
    if tuple(x3.shape[1:]) != (1, 256, DECIMATED_T1 - DECIMATED_T0):
        raise ValueError(f"Bad translator input {tuple(x3.shape)}")
    if tuple(normalized_decimated_rf.shape) != (1081, 256, 64):
        raise ValueError(f"Bad complete RF {tuple(normalized_decimated_rf.shape)}")
    tx_indices = np.asarray(keep, dtype=np.int64)
    if len(tx_indices) != len(x3) or len(set(tx_indices.tolist())) != len(tx_indices):
        raise ValueError("Translator transmitters do not match x3")
    if not np.array_equal(np.sort(tx_indices), tx_indices):
        raise ValueError("Translator transmitter indices must be sorted")
    if np.any(tx_indices < 0) or np.any(tx_indices >= 64):
        raise ValueError("Transmitter index outside 0..63")
    if len(decimated_time) != normalized_decimated_rf.shape[0]:
        raise ValueError("Time/RF mismatch")
    device = x3.device
    if normalized_decimated_rf.device != device:
        raise ValueError("x3 and complete RF must share a device")
    translated_batches = []
    for start in range(0, len(x3), batch_size):
        batch = x3[start:start + batch_size]
        if activation_checkpoint and torch.is_grad_enabled():
            translated_batches.append(checkpoint(model, batch, use_reentrant=False)[:, 0])
        else:
            translated_batches.append(model(batch)[:, 0])
    translated = torch.cat(translated_batches, 0)
    tvec = torch.as_tensor(decimated_time, device=device, dtype=torch.float64)
    frequencies = torch.as_tensor(physics.XFREQS, device=device, dtype=torch.float64)
    dt = float(decimated_time[1] - decimated_time[0])
    kernel = (torch.exp(-1j * 2 * torch.pi * frequencies[:, None] * tvec[None])
              * dt)
    tof = torch.as_tensor(physics.geomTOFs[physics.TXs],
                          device=device, dtype=torch.float64)
    ge = torch.as_tensor(physics.geo_err[physics.TXs],
                         device=device, dtype=torch.float64)
    phase = torch.exp(1j * physics.SIGN * 2 * torch.pi *
                      frequencies[None, None] * ge[:, :, None])
    twinpre = 0.05 * float(physics.geomTOFs.max())
    local = {int(tx): index for index, tx in enumerate(tx_indices)}
    spectra = []
    for tx in range(64):
        signal = normalized_decimated_rf[:, :, tx]
        if tx in local:
            signal = signal.clone()
            signal[DECIMATED_T0:DECIMATED_T1] = translated[local[tx]].T
        early = (tof[tx][None] - tvec[:, None]).clamp_min(0) / twinpre
        window = torch.exp(-0.5 * early.square())
        spectrum = (kernel @ (window * signal.to(torch.float64)).to(torch.complex128)).T
        spectra.append(spectrum * phase[tx])
    rec = torch.stack(spectra, 0)
    accepted = torch.as_tensor(physics.inclTx, device=device, dtype=torch.float64)
    filtered = []
    for fi in range(len(physics.XFREQS)):
        line = rec[:, :, fi]
        magnitude = accepted * line.abs()
        nout = int(np.ceil(0.01 * magnitude.numel()))
        outliers = torch.topk(magnitude.reshape(-1).detach(), nout).indices
        mask = torch.ones(magnitude.numel(), device=device, dtype=torch.float64)
        mask[outliers] = 0
        filtered.append(line * mask.reshape(64, 256))
    rec = torch.stack(filtered, -1)
    if not torch.isfinite(rec).all():
        raise FloatingPointError("Non-finite translated receiver data")
    if len(physics.DIFFS):
        raise NotImplementedError("Full-acquisition path expects the paper's two base frequencies")
    return rec[:, :, physics._BSEL].to(torch.complex64), translated
