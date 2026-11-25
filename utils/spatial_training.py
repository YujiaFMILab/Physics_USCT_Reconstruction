# SPDX-License-Identifier: MIT
"""Differentiable translator training helpers."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

os.environ["USCT_FREQS"] = "0.9,1.1"
os.environ["USCT_EXCL"] = "63"
for name in ("USCT_XFREQS", "USCT_DIFF", "USCT_KLP_FRAC"):
    os.environ.pop(name, None)

from utils import bp_features as physics
from utils.differentiable_translation import translated_receiver_data
from utils.implicit_helmholtz import (
    complex_backprojection, embed_seed_torch, feature_stack, normalized_selected,
)
from utils.models import DriftUNet, UNet
from utils.paper_data import (
    MASK, PAPER_ROOT, feature_path_3d, require_conda_environment, samples_3d,
    sha256_file,
)
from utils.three_d import SELECTED_CHANNELS, SOS_CENTER, SOS_SCALE
from utils.translation import (
    TIME_DECIMATION, TranslatorUNet, build_dtft,
    load_rf_array, translator_cache_path,
)




def load_frozen_model(path: Path, cls, **kwargs):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    provenance = checkpoint.get("provenance", {})
    if provenance.get("test_split_accessed", True):
        raise PermissionError(path)
    model = cls(**kwargs).cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    model.requires_grad_(False)
    return model


def load_case(record: dict, device: torch.device) -> dict:
    with np.load(translator_cache_path(record), allow_pickle=False) as cache:
        x3 = cache["x3"].copy()
        x2 = cache["x2"].copy()
        keep = cache["tx"].astype(np.int64)
        scale3 = float(cache["s3"])
    with np.load(feature_path_3d("round1", record), allow_pickle=False) as cache:
        tof = cache["tof"].astype(np.float32)
        raw_features = cache["physics"].astype(np.float32)
        raw_rec = cache["rec"].astype(np.complex64)
        gt_sos = cache["gt_sos"].astype(np.float32)
        gt_atten = cache["gt_atten"].astype(np.float32)
    rf, time_vector, source_dtype = load_rf_array(Path(record["rf_path"]))
    if source_dtype != "float32":
        raise TypeError(f"Unexpected RF precision {source_dtype}")
    full = np.ascontiguousarray(rf[::TIME_DECIMATION] / np.float32(scale3),
                              dtype=np.float32)
    del rf
    window, kernel_real, kernel_imag, _ = build_dtft(
        {"rf_3d_path": record["rf_path"]}, device=str(device))
    return {
        "record": record, "x3": torch.from_numpy(x3[:, None]).to(device),
        "x2": torch.from_numpy(x2).to(device), "keep": keep,
        "full": torch.from_numpy(full).to(device),
        "time": time_vector[::TIME_DECIMATION],
        "tof": torch.from_numpy(tof).to(device),
        "raw_features": torch.from_numpy(raw_features).to(device),
        "raw_rec": torch.from_numpy(raw_rec).to(device),
        "gt_sos": torch.from_numpy(gt_sos).to(device),
        "gt_atten": torch.from_numpy(gt_atten).to(device),
        "window": window, "kernel_real": kernel_real,
        "kernel_imag": kernel_imag,
    }


def frequency_loss(predicted: torch.Tensor, case: dict) -> torch.Tensor:
    target = case["x2"]
    window = case["window"][case["keep"]]
    real = case["kernel_real"].T
    imag = case["kernel_imag"].T
    pred_weighted = predicted * window
    target_weighted = target * window
    pred_r, pred_i = pred_weighted @ real, pred_weighted @ imag
    true_r, true_i = target_weighted @ real, target_weighted @ imag
    numerator = ((pred_r - true_r).square() + (pred_i - true_i).square()).sum()
    denominator = (true_r.square() + true_i.square()).sum().clamp_min(1e-30)
    return numerator / denominator


def forward_case(translator, stage1, stage2, backprojector, case: dict,
                 latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rec, translated = translated_receiver_data(
        translator, case["x3"], case["keep"], case["full"], case["time"],
        batch_size=8, activation_checkpoint=torch.is_grad_enabled())
    grid = np.linspace(-physics.FOV / 2, physics.FOV / 2, physics.NPIX)
    water_seed = embed_seed_torch(case["tof"], grid)
    first_field = complex_backprojection(backprojector, water_seed, rec)
    first_features = feature_stack(backprojector, first_field)
    first_input = torch.cat([
        ((case["tof"] - SOS_CENTER) / SOS_SCALE)[None],
        normalized_selected(case["raw_features"], SELECTED_CHANNELS),
        normalized_selected(first_features, SELECTED_CHANNELS),
    ], 0)[None]
    first_delta = (checkpoint(stage1, first_input, use_reentrant=False)
                   if torch.is_grad_enabled() else stage1(first_input))
    first_prediction = (first_input[:, :1] + first_delta)[0, 0]
    seed = embed_seed_torch(first_prediction * SOS_SCALE + SOS_CENTER, grid)
    raw_field = complex_backprojection(backprojector, seed, case["raw_rec"])
    translated_field = complex_backprojection(backprojector, seed, rec)
    raw_second = feature_stack(backprojector, raw_field)
    translated_second = feature_stack(backprojector, translated_field)
    condition = torch.cat([
        first_prediction[None],
        normalized_selected(raw_second, SELECTED_CHANNELS),
        normalized_selected(translated_second, SELECTED_CHANNELS),
    ], 0)[None]
    second_input = torch.cat([latent, condition], 1)
    second_delta = (checkpoint(stage2, second_input, use_reentrant=False)
                    if torch.is_grad_enabled() else stage2(second_input))
    final_prediction = condition[:, :1] + second_delta[:, :1]
    mask = torch.from_numpy(MASK).to(case["gt_sos"].device)
    image = (((final_prediction[0, 0] * SOS_SCALE + SOS_CENTER) - case["gt_sos"])
             .abs() * mask).sum() / mask.sum()
    return image, frequency_loss(translated, case)


def save_atomic(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".pt", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

