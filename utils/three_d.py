# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Shared contracts for the paper 3D-acquisition reconstruction arm."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from . import bp_features as physics
from .paper_data import (
    MASK, PAPER_ROOT, feature_path_3d, physics_channel_indices, sha256_file,
)

CONFIG_PATH = PAPER_ROOT / "configs" / "final_3d_transfer.json"
SOS_CENTER = 1500.0
SOS_SCALE = 50.0
ATTENUATION_SCALE = 0.1
SELECTED_CHANNELS = physics_channel_indices(2, (0, 1), (0, 1))
REGIMES = ("transfer",)
TRAINED_REGIMES = ("transfer",)


def config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def load_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import scipy.io as sio
    data = sio.loadmat(path, variable_names=["gt_sos_slice", "gt_atten_slice", "dx"])
    required = {"gt_sos_slice", "gt_atten_slice", "dx"}
    missing = required - data.keys()
    if missing:
        raise KeyError(f"Missing {sorted(missing)} in {path}")
    sos = np.asarray(data["gt_sos_slice"], dtype=np.float64)
    attenuation = np.asarray(data["gt_atten_slice"], dtype=np.float64)
    if sos.shape != attenuation.shape or sos.ndim != 2 or sos.shape[0] != sos.shape[1]:
        raise ValueError(f"Unexpected GT shapes in {path}: {sos.shape}, {attenuation.shape}")
    dx = float(np.asarray(data["dx"]).squeeze())
    grid = (np.arange(sos.shape[0]) - (sos.shape[0] - 1) / 2.0) * dx
    return sos, attenuation, grid


def resampled_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    sos, attenuation, grid = load_ground_truth(path)
    return (
        physics.resample_to_fov(sos, grid).astype(np.float32),
        physics.resample_to_fov(attenuation, grid).astype(np.float32),
    )


def normalized_channels(channels: np.ndarray) -> np.ndarray:
    selected = np.asarray(channels, dtype=np.float32)[SELECTED_CHANNELS].copy()
    std = selected.reshape(len(SELECTED_CHANNELS), -1).std(axis=1)
    if np.any(std <= 1e-12) or not np.isfinite(std).all():
        raise FloatingPointError("Degenerate physics channel")
    selected /= std[:, None, None]
    return selected


def stage1_input(record: dict) -> np.ndarray:
    path = feature_path_3d("round1", record)
    with np.load(path, allow_pickle=False) as cache:
        if str(cache["sample_id"].item()) != record["sample_id"]:
            raise ValueError(f"Round-1 sample mismatch: {path}")
        tof = cache["tof"].astype(np.float32)
        channels = normalized_channels(cache["physics"])
    return np.concatenate([
        ((tof - SOS_CENTER) / SOS_SCALE)[None], channels
    ]).astype(np.float32)


def stage1_training_arrays(records: list[dict], blur_sigma: float = 0.8):
    inputs = np.empty((len(records), 9, 256, 256), dtype=np.float16)
    targets = np.empty((len(records), 256, 256), dtype=np.float16)
    raw = np.empty((len(records), 256, 256), dtype=np.float16)
    for index, record in enumerate(records):
        path = feature_path_3d("round1", record)
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["sample_id"].item()) != record["sample_id"]:
                raise ValueError(f"Round-1 sample mismatch: {path}")
            if str(cache["split"].item()) != record["split"]:
                raise ValueError(f"Round-1 split mismatch: {path}")
            tof = cache["tof"].astype(np.float32)
            channels = normalized_channels(cache["physics"])
            sos = cache["gt_sos"].astype(np.float32)
        inputs[index] = np.concatenate([
            ((tof - SOS_CENTER) / SOS_SCALE)[None], channels
        ]).astype(np.float16)
        target = gaussian_filter(sos, blur_sigma) if blur_sigma else sos
        targets[index] = ((target - SOS_CENTER) / SOS_SCALE).astype(np.float16)
        raw[index] = ((sos - SOS_CENTER) / SOS_SCALE).astype(np.float16)
    return inputs, targets, raw


def verify_initialization_artifact(stage: str) -> Path:
    entry = config()["initialization_artifacts"][stage]
    path = PAPER_ROOT / entry["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != entry["sha256"]:
        raise ValueError(f"{stage} initialization hash mismatch: {actual}")
    return path
