# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Manifest and feature helpers shared by the paper runners."""
from __future__ import annotations

import hashlib
import json
import sys
import os
from pathlib import Path
from typing import Iterable

import numpy as np


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("RECON_DATA_ROOT", str(PAPER_ROOT / "data"))).expanduser().resolve()
DEFAULT_MANIFEST = PAPER_ROOT / "paper_split_seed20260909.json"
NPIX = 256
FOV_MM = 130.0
GRID_MM = np.linspace(-FOV_MM / 2, FOV_MM / 2, NPIX)
GX_MM, GY_MM = np.meshgrid(GRID_MM, GRID_MM)
MASK = (np.hypot(GX_MM, GY_MM) <= 62.0).astype(np.float32)


def require_conda_environment(name: str = "ut") -> None:
    """Validate Python compatibility; environment names are user-defined."""
    if sys.version_info < (3, 10):
        raise EnvironmentError("Python 3.10 or newer is required")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    path = path.resolve()
    data = json.loads(path.read_text())
    if data.get("split_unit") not in {"phantom_folder", "phantom folder ID"}:
        raise ValueError(f"Unsupported split unit in {path}: {data.get('split_unit')}")
    if not isinstance(data.get("phantoms"), list):
        raise ValueError(f"Manifest has no phantom inventory: {path}")
    return data


def sample_id(phantom_id: str, z_offset: int) -> str:
    return f"phantom_{phantom_id}_zoff{z_offset:+d}"


def samples_2d(splits: Iterable[str], manifest_path: Path = DEFAULT_MANIFEST,
               *, allow_test: bool = False) -> list[dict]:
    """Return stable, phantom-disjoint 2D sample records.

    Feature/training runners call this with train/validation only. Requiring an
    explicit ``allow_test`` prevents a typo from opening the paper test data.
    """
    requested = tuple(dict.fromkeys(splits))
    valid = {"train", "validation", "test"}
    unknown = set(requested) - valid
    if unknown:
        raise ValueError(f"Unknown split(s): {sorted(unknown)}")
    if "test" in requested and not allow_test:
        raise PermissionError(
            "The paper test split is locked. Test access is not available to "
            "feature-generation or training runners.")

    manifest_path = manifest_path.resolve()
    manifest = load_manifest(manifest_path)
    records = []
    for phantom in manifest["phantoms"]:
        assignment = phantom["assignment"]
        if assignment not in requested:
            continue
        for acquisition in phantom["acquisitions"]:
            if not acquisition["usable_for"]["2d_reconstruction"]:
                continue
            z_offset = int(acquisition["z_offset_voxels"])
            files = acquisition["files"]
            record = {
                "sample_id": sample_id(phantom["phantom_id"], z_offset),
                "phantom_id": phantom["phantom_id"],
                "z_offset_voxels": z_offset,
                "split": assignment,
                "scope": phantom["scope"],
                "source_batch": phantom["source_batch_2d"],
                "rf_path": str((PROJECT_ROOT / files["rf_2d"]).resolve()),
                "gt_path": str((PROJECT_ROOT / files["gt_2d"]).resolve()),
            }
            if (not Path(record["rf_path"]).is_file()
                    or not Path(record["gt_path"]).is_file()):
                raise FileNotFoundError(f"Missing source for {record['sample_id']}")
            records.append(record)
    records.sort(key=lambda item: (
        requested.index(item["split"]), int(item["phantom_id"]),
        item["z_offset_voxels"]))
    ids = [record["sample_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate 2D sample IDs in manifest")
    return records


def samples_3d(splits: Iterable[str], manifest_path: Path = DEFAULT_MANIFEST,
               *, allow_test: bool = False) -> list[dict]:
    """Return stable, phantom-disjoint 3D-acquisition sample records."""
    requested = tuple(dict.fromkeys(splits))
    valid = {"train", "validation", "test"}
    unknown = set(requested) - valid
    if unknown:
        raise ValueError(f"Unknown split(s): {sorted(unknown)}")
    if "test" in requested and not allow_test:
        raise PermissionError(
            "The paper test split is locked. Test access is not available to "
            "feature-generation or training runners.")
    manifest_path = manifest_path.resolve()
    manifest = load_manifest(manifest_path)
    records = []
    for phantom in manifest["phantoms"]:
        assignment = phantom["assignment"]
        if assignment not in requested or phantom["scope"] != "paired_2d_3d":
            continue
        for acquisition in phantom["acquisitions"]:
            if not acquisition["usable_for"]["3d_reconstruction"]:
                continue
            z_offset = int(acquisition["z_offset_voxels"])
            files = acquisition["files"]
            record = {
                "sample_id": sample_id(phantom["phantom_id"], z_offset),
                "phantom_id": phantom["phantom_id"],
                "z_offset_voxels": z_offset,
                "split": assignment,
                "scope": phantom["scope"],
                "source_batch": phantom["source_batch_3d"],
                "rf_path": str((PROJECT_ROOT / files["rf_3d"]).resolve()),
                "gt_path": str((PROJECT_ROOT / files["gt_3d"]).resolve()),
            }
            if (not Path(record["rf_path"]).is_file()
                    or not Path(record["gt_path"]).is_file()):
                raise FileNotFoundError(f"Missing source for {record['sample_id']}")
            records.append(record)
    records.sort(key=lambda item: (
        requested.index(item["split"]), int(item["phantom_id"]),
        item["z_offset_voxels"]))
    ids = [record["sample_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate 3D sample IDs in manifest")
    return records


def feature_path(round_name: str, record: dict) -> Path:
    if round_name not in {"round1", "round2"}:
        raise ValueError(round_name)
    return PAPER_ROOT / "features_2d" / round_name / f"{record['sample_id']}.npz"


def feature_path_3d(round_name: str, record: dict,
                    regime: str | None = None) -> Path:
    if round_name == "round1":
        if regime is not None:
            raise ValueError("Round-1 3D features are shared across regimes")
        return PAPER_ROOT / "features_3d" / "round1" / f"{record['sample_id']}.npz"
    if round_name == "round2" and regime in {"zero_shot", "scratch", "transfer"}:
        return (PAPER_ROOT / "features_3d" / "round2" / regime /
                f"{record['sample_id']}.npz")
    raise ValueError((round_name, regime))


def physics_channel_indices(nfreq: int = 2, banks=(0, 1),
                            components=(0, 1)) -> list[int]:
    """Indices for bank-major/frequency-major/[Re, Im, magnitude] caches."""
    return sorted(
        3 * nfreq * bank + 3 * frequency + component
        for bank in banks
        for frequency in range(nfreq)
        for component in components)


def gdl(prediction, target, mask):
    """Two-axis gradient-difference loss."""
    dp = prediction[..., 1:, :] - prediction[..., :-1, :]
    dy = target[..., 1:, :] - target[..., :-1, :]
    adjacent = mask[..., 1:, :] * mask[..., :-1, :]
    loss = ((dp - dy).abs() * adjacent).sum() / adjacent.sum().clamp_min(1)
    dp = prediction[..., :, 1:] - prediction[..., :, :-1]
    dy = target[..., :, 1:] - target[..., :, :-1]
    adjacent = mask[..., :, 1:] * mask[..., :, :-1]
    return loss + ((dp - dy).abs() * adjacent).sum() / adjacent.sum().clamp_min(1)
