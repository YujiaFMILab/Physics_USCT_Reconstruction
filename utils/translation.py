# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Contracts for the paper 3D-to-2D RF translator and augmented 3D consumer.

The translator operates on a 448-sample time-domain crop for one transmitter at a
time. RF is loaded and cached as float32. Reconstruction keeps the original 3D
features and appends translated features; added first-layer weights start at zero.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("USCT_FREQS", "0.9,1.1")
os.environ.setdefault("USCT_EXCL", "63")

from . import bp_features as physics
from .paper_data import DEFAULT_MANIFEST, PAPER_ROOT, PROJECT_ROOT, load_manifest
from .three_d import SOS_CENTER, SOS_SCALE, normalized_channels

CONFIG_PATH = PAPER_ROOT / "configs" / "final_3d_translation.json"
TRANSLATOR_CACHE = PAPER_ROOT / "translator_cache" / "float32"
TRANSLATED_R1 = PAPER_ROOT / "features_3d" / "translated" / "round1"
AUGMENTED_R2 = PAPER_ROOT / "features_3d" / "round2" / "raw_plus_translated"
MODEL_ROOT = PAPER_ROOT / "model_weights" / "3d" / "raw_plus_translated"
TRANSLATOR_MODEL_ROOT = PAPER_ROOT / "model_weights" / "translator"

SOURCE_T0 = 1264
SOURCE_T1 = 2160
TIME_DECIMATION = 2
DECIMATED_T0 = SOURCE_T0 // TIME_DECIMATION
DECIMATED_T1 = SOURCE_T1 // TIME_DECIMATION
NT = (SOURCE_T1 - SOURCE_T0) // TIME_DECIMATION
TX_SKIP = {0}
QC_RELATIVE_PEAK = 1e-2
TRANSLATOR_WIDTHS = (32, 64, 128, 256)
RAW_CHANNELS = 8
AUGMENTED_CONDITION_CHANNELS = 1 + RAW_CHANNELS + RAW_CHANNELS


def config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def translator_records(splits: Iterable[str], manifest_path: Path = DEFAULT_MANIFEST,
                       *, allow_test: bool = False) -> list[dict]:
    requested = tuple(dict.fromkeys(splits))
    if set(requested) - {"train", "validation", "test"}:
        raise ValueError(requested)
    if "test" in requested and not allow_test:
        raise PermissionError("Translator test split is locked")
    manifest = load_manifest(manifest_path)
    records = []
    for phantom in manifest["phantoms"]:
        assignment = phantom["assignment"]
        if assignment not in requested or phantom["scope"] != "paired_2d_3d":
            continue
        for acquisition in phantom["acquisitions"]:
            usable = acquisition["usable_for"].get("3d_to_2d_translation", False)
            if not usable:
                continue
            zoff = int(acquisition["z_offset_voxels"])
            files = acquisition["files"]
            sid = f"phantom_{phantom['phantom_id']}_zoff{zoff:+d}"
            record = {
                "sample_id": sid,
                "phantom_id": phantom["phantom_id"],
                "z_offset_voxels": zoff,
                "split": assignment,
                "rf_3d_path": str((PROJECT_ROOT / files["rf_3d"]).resolve()),
                "rf_2d_path": str((PROJECT_ROOT / files["rf_2d"]).resolve()),
            }
            for key in ("rf_3d_path", "rf_2d_path"):
                if not Path(record[key]).is_file():
                    raise FileNotFoundError(record[key])
            records.append(record)
    records.sort(key=lambda r: (requested.index(r["split"]), int(r["phantom_id"]),
                                r["z_offset_voxels"]))
    ids = [r["sample_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate translator sample IDs")
    return records


def translator_cache_path(record: dict) -> Path:
    return TRANSLATOR_CACHE / f"{record['sample_id']}.npz"


def translated_round1_path(record: dict) -> Path:
    return TRANSLATED_R1 / f"{record['sample_id']}.npz"


def augmented_round2_path(record: dict) -> Path:
    return AUGMENTED_R2 / f"{record['sample_id']}.npz"


def load_rf_array(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    data = sio.loadmat(path, variable_names=["full_dataset", "time"])
    if "full_dataset" not in data or "time" not in data:
        raise KeyError(f"full_dataset/time missing from {path}")
    source = np.asarray(data["full_dataset"])
    if source.dtype.kind != "f" or source.dtype.itemsize < 4:
        raise TypeError(f"RF must be float32 or better, got {source.dtype} in {path}")
    if not np.isfinite(source).all():
        raise FloatingPointError(f"Non-finite RF in {path}")
    time = np.asarray(data["time"], dtype=np.float64).ravel()
    if source.shape[0] != time.size:
        raise ValueError(f"RF/time mismatch in {path}")
    return np.asarray(source, dtype=np.float32), time, str(source.dtype)


def dead_transmitters(array: np.ndarray) -> set[int]:
    peak = np.abs(array).max(axis=0)
    per_tx = np.median(peak, axis=0)
    reference = float(np.median(per_tx))
    if not np.isfinite(reference) or reference <= 0:
        raise FloatingPointError("Invalid acquisition transmitter scale")
    return set(np.flatnonzero(per_tx < reference * QC_RELATIVE_PEAK).tolist())


def acceptance_mask(transmitters: np.ndarray) -> np.ndarray:
    receiver = np.arange(256)[:, None]
    element = (np.asarray(transmitters) * 4)[None, :]
    distance = np.abs(receiver - element)
    return np.minimum(distance, 256 - distance) > 63


def acquisition_scale(crop: np.ndarray, keep: np.ndarray) -> float:
    accepted = acceptance_mask(keep)
    value = float(np.median(np.abs(crop[:, :, keep]).max(axis=0)[accepted]))
    if not np.isfinite(value) or value <= 0:
        raise FloatingPointError(f"Invalid RF scale {value}")
    return value


def load_normalized_pair(record: dict):
    rf3, time3, dtype3 = load_rf_array(Path(record["rf_3d_path"]))
    rf2, time2, dtype2 = load_rf_array(Path(record["rf_2d_path"]))
    crop3 = rf3[SOURCE_T0:SOURCE_T1]
    crop2 = rf2[SOURCE_T0:SOURCE_T1, :, ::4]
    if crop3.shape != (SOURCE_T1 - SOURCE_T0, 256, 64):
        raise ValueError(f"Unexpected 3D crop shape {crop3.shape}")
    if crop2.shape != crop3.shape:
        raise ValueError(f"Paired crop mismatch {crop3.shape} vs {crop2.shape}")
    dead = dead_transmitters(crop3) | dead_transmitters(crop2) | TX_SKIP
    keep = np.asarray([tx for tx in range(64) if tx not in dead], dtype=np.int16)
    if len(keep) < 32:
        raise RuntimeError(f"Only {len(keep)} usable transmitters")
    s3 = acquisition_scale(crop3, keep)
    s2 = acquisition_scale(crop2, keep)
    x3 = crop3[:, :, keep].transpose(2, 1, 0)[:, :, ::TIME_DECIMATION] / np.float32(s3)
    x2 = crop2[:, :, keep].transpose(2, 1, 0)[:, :, ::TIME_DECIMATION] / np.float32(s2)
    if x3.shape != (len(keep), 256, NT) or x2.shape != x3.shape:
        raise ValueError((x3.shape, x2.shape))
    return (np.ascontiguousarray(x3, dtype=np.float32),
            np.ascontiguousarray(x2, dtype=np.float32), keep,
            np.asarray(sorted(dead), dtype=np.int16), s3, s2,
            time3, time2, dtype3, dtype2)


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


def translator_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), group_norm(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), group_norm(cout), nn.ReLU(inplace=True))


class TranslatorUNet(nn.Module):
    """Center-plane time-domain 3D-to-2D RF translator."""

    def __init__(self, widths=TRANSLATOR_WIDTHS):
        super().__init__()
        self.enc = nn.ModuleList()
        channels = 1
        for width in widths:
            self.enc.append(translator_block(channels, width))
            channels = width
        self.mid = translator_block(channels, channels * 2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        channels = widths[-1] * 2
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(channels, width, 2, 2))
            self.dec.append(translator_block(2 * width, width))
            channels = width
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        skips = []
        hidden = waveform
        for encoder in self.enc:
            hidden = encoder(hidden)
            skips.append(hidden)
            hidden = F.max_pool2d(hidden, 2)
        hidden = self.mid(hidden)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            hidden = up(hidden)
            hidden = decoder(torch.cat([hidden, skip], dim=1))
        return self.head(hidden)


def build_dtft(record: dict, device: str = "cuda"):
    _, time3, _ = load_rf_array(Path(record["rf_3d_path"]))
    tvec = time3[SOURCE_T0:SOURCE_T1:TIME_DECIMATION]
    if len(tvec) != NT:
        raise ValueError(len(tvec))
    twin = 0.05 * physics.geomTOFs.max()
    window = np.empty((64, 256, NT), dtype=np.float32)
    for tx in range(64):
        arrival = physics.geomTOFs[physics.TXs[tx]]
        argument = np.clip(arrival[None] - tvec[:, None], 0, None) / twin
        window[tx] = np.exp(-0.5 * argument ** 2).T
    frequencies = np.asarray((0.9e6, 1.1e6), dtype=np.float64)
    dt = float(tvec[1] - tvec[0])
    kernel = np.exp(-1j * 2 * np.pi * frequencies[:, None] * tvec[None]) * dt
    return (torch.from_numpy(window).to(device),
            torch.from_numpy(kernel.real.astype(np.float32)).to(device),
            torch.from_numpy(kernel.imag.astype(np.float32)).to(device), tvec)


def expand_prefix_state(model: nn.Module, source_state: dict) -> tuple[dict, list[str]]:
    """Copy a smaller-input checkpoint and zero only newly appended input weights."""
    target_state = model.state_dict()
    expanded = []
    for key, target in target_state.items():
        if key not in source_state:
            raise KeyError(f"Missing source parameter {key}")
        source = source_state[key]
        if source.shape == target.shape:
            target_state[key] = source.detach().clone()
        elif (source.ndim == 4 and target.ndim == 4 and
              source.shape[0] == target.shape[0] and
              source.shape[2:] == target.shape[2:] and
              source.shape[1] < target.shape[1]):
            value = torch.zeros_like(target)
            value[:, :source.shape[1]] = source
            target_state[key] = value
            expanded.append(key)
        else:
            raise ValueError(f"Cannot expand {key}: {tuple(source.shape)} -> {tuple(target.shape)}")
    return target_state, expanded


def augmented_stage1_input(record: dict) -> np.ndarray:
    from .paper_data import feature_path_3d
    raw_path = feature_path_3d("round1", record)
    translated_path = translated_round1_path(record)
    with np.load(raw_path, allow_pickle=False) as raw:
        tof = raw["tof"].astype(np.float32)
        raw_channels = normalized_channels(raw["physics"])
    with np.load(translated_path, allow_pickle=False) as translated:
        translated_channels = normalized_channels(translated["physics"])
    value = np.concatenate([
        ((tof - SOS_CENTER) / SOS_SCALE)[None], raw_channels, translated_channels])
    if value.shape != (AUGMENTED_CONDITION_CHANNELS, 256, 256):
        raise ValueError(value.shape)
    return value.astype(np.float32)
