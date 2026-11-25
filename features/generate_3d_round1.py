#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Generate leakage-free Round-1 features from elevation-focused 3D RF."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import json
import logging
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.io as sio

os.environ["USCT_FREQS"] = "0.9,1.1"
os.environ["USCT_EXCL"] = "63"
for _name in ("USCT_XFREQS", "USCT_DIFF", "USCT_KLP_FRAC"):
    os.environ.pop(_name, None)

from utils import bp_features as physics
from utils.paper_data import (
    DEFAULT_MANIFEST, PAPER_ROOT, feature_path_3d, require_conda_environment,
    samples_3d, sha256_file,
)
from utils.three_d import CONFIG_PATH, load_ground_truth

CACHE_SCHEMA = 1
INDEX_PATH = PAPER_ROOT / "features_3d" / "round1_index.json"
LOG_PATH = PAPER_ROOT / "logs" / "generate_3d_round1.log"


def logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    result = logging.getLogger("generate_3d_round1")
    result.setLevel(logging.INFO)
    result.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_PATH, mode="a")):
        handler.setFormatter(fmt)
        result.addHandler(handler)
    return result


def load_rf(path: Path):
    data = sio.loadmat(path, variable_names=["full_dataset", "time"])
    if "full_dataset" not in data or "time" not in data:
        raise KeyError(f"full_dataset/time missing from {path}")
    source = np.asarray(data["full_dataset"])
    if source.dtype.kind != "f" or source.dtype.itemsize < 4:
        raise TypeError(f"3D RF must be float32 or better, got {source.dtype} in {path}")
    selected = source[::2]
    if selected.shape[1:] != (256, 64):
        raise ValueError(f"Unexpected 3D RF shape after time stride: {selected.shape}")
    if not np.isfinite(selected).all():
        raise FloatingPointError(f"Non-finite source RF in {path}")
    peak = float(np.max(np.abs(selected)))
    rf = np.ascontiguousarray(selected, dtype=np.float32)
    time_vector = np.asarray(data["time"]).ravel().astype(np.float64)[::2]
    if rf.shape[0] != time_vector.size:
        raise ValueError(f"RF/time mismatch in {path}: {rf.shape}, {time_vector.shape}")
    return rf, time_vector, str(source.dtype), peak


def save_atomic(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate(path: Path, record: dict):
    with np.load(path, allow_pickle=False) as cache:
        required = {
            "sample_id", "split", "tof", "physics", "gt_sos", "gt_atten",
            "rec", "relative_residual", "metadata_json",
        }
        missing = required - set(cache.files)
        if missing:
            raise ValueError(f"{path} missing {sorted(missing)}")
        if str(cache["sample_id"].item()) != record["sample_id"]:
            raise ValueError(f"Sample mismatch in {path}")
        if str(cache["split"].item()) != record["split"]:
            raise ValueError(f"Split mismatch in {path}")
        expected = {
            "tof": ((256, 256), np.dtype(np.float16)),
            "physics": ((12, 256, 256), np.dtype(np.float32)),
            "gt_sos": ((256, 256), np.dtype(np.float16)),
            "gt_atten": ((256, 256), np.dtype(np.float16)),
            "rec": ((64, 256, 2), np.dtype(np.complex64)),
            "relative_residual": ((2,), np.dtype(np.float32)),
        }
        for key, (shape, dtype) in expected.items():
            if cache[key].shape != shape or cache[key].dtype != dtype:
                raise TypeError(
                    f"Bad {key} in {path}: {cache[key].shape}/{cache[key].dtype}")
            if not np.isfinite(cache[key]).all():
                raise FloatingPointError(f"Non-finite {key} in {path}")
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata["cache_schema"] != CACHE_SCHEMA or metadata["test_split_accessed"]:
            raise ValueError(f"Invalid metadata in {path}")
        precision = metadata["precision"]
        if precision["rf_working"] != "float32" or precision["dtft"] != "complex128":
            raise TypeError(f"RF precision contract failure in {path}")


def write_index(records: list[dict], manifest: Path):
    available = []
    for record in records:
        path = feature_path_3d("round1", record)
        if path.is_file():
            validate(path, record)
            available.append(record["sample_id"])
    payload = {
        "schema_version": 1,
        "cache_schema": CACHE_SCHEMA,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256_file(manifest),
        "config_sha256": sha256_file(CONFIG_PATH),
        "allowed_splits": ["train", "validation"],
        "test_split_accessed": False,
        "expected_counts": dict(Counter(r["split"] for r in records)),
        "available_count": len(available),
        "missing_count": len(records) - len(available),
        "generation_complete": len(available) == len(records),
        "available_sample_ids": available,
        "layout": {
            "physics": "bank-major, frequency-major, component-major",
            "banks_cycles_per_m": [250.0, 500.0],
            "frequencies_mhz": [0.9, 1.1],
            "components": ["real", "imaginary", "magnitude"],
            "precision": {
                "rf_source_minimum": "float32",
                "rf_working": "float32",
                "dtft": "complex128",
                "cached_frequency_domain_rf": "complex64",
                "physics_features": "float32",
                "cached_ground_truth_sos": "float16",
                "cached_ground_truth_attenuation": "float16",
            },
        },
    }
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    report = logger()
    records = samples_3d(("train", "validation"), args.manifest)
    counts = Counter(r["split"] for r in records)
    expected = json.loads(CONFIG_PATH.read_text())["data"]["expected_acquisitions"]
    if (counts["train"], counts["validation"]) != (expected["train"], expected["validation"]):
        raise RuntimeError(f"Manifest counts differ: {counts}")
    report.info("3D Round-1: %s; TEST LOCKED", dict(counts))
    missing = []
    for record in records:
        path = feature_path_3d("round1", record)
        if path.is_file():
            validate(path, record)
        else:
            missing.append(record)
    write_index(records, args.manifest)
    if args.verify_only:
        report.info("verified=%d missing=%d", len(records) - len(missing), len(missing))
        return
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        missing = missing[:args.limit]
    if not missing:
        report.info("All requested caches exist and validate")
        return
    extractor = physics.WaterBackprojector()
    backprojector = physics.SeedBackprojector()
    tof_reconstructor = physics.TOFRecon()
    started = time.time()
    for number, record in enumerate(missing, 1):
        sample_started = time.time()
        rf, time_vector, source_dtype, source_peak = load_rf(Path(record["rf_path"]))
        tof = tof_reconstructor(rf, time_vector)
        receiver_data = extractor.extract_rec(rf, time_vector)
        channels = backprojector(
            tof, tof_reconstructor.gtof, receiver_data,
            k_lp=(250.0, 500.0), lp_order=8)
        stack = np.stack([
            physics.resample_to_fov(channels[f][3 * b + c], physics.x)
            for b in range(2) for f in range(2) for c in range(3)
        ]).astype(np.float32)
        sos, attenuation, gt_grid = load_ground_truth(Path(record["gt_path"]))
        metadata = {
            "cache_schema": CACHE_SCHEMA,
            "sample_id": record["sample_id"],
            "phantom_id": record["phantom_id"],
            "z_offset_voxels": record["z_offset_voxels"],
            "split": record["split"],
            "source_batch": record["source_batch"],
            "rf_path": record["rf_path"],
            "gt_path": record["gt_path"],
            "frequencies_mhz": [0.9, 1.1],
            "cutoffs_cycles_per_m": [250.0, 500.0],
            "lowpass": "butterworth_order_8",
            "acceptance_exclusion_elements_each_side": 63,
            "precision": {
                "rf_source": source_dtype,
                "rf_working": "float32",
                "time_vector": "float64",
                "dtft": "complex128",
                "physics_features": "float32",
                "cached_frequency_domain_rf": "complex64",
                "cached_ground_truth_sos": "float16",
                "cached_ground_truth_attenuation": "float16",
                "rf_source_peak_abs": source_peak,
            },
            "runtime_environment": "ut",
            "test_split_accessed": False,
        }
        path = feature_path_3d("round1", record)
        save_atomic(
            path,
            sample_id=np.asarray(record["sample_id"]),
            phantom_id=np.asarray(record["phantom_id"]),
            z_offset_voxels=np.asarray(record["z_offset_voxels"], dtype=np.int32),
            split=np.asarray(record["split"]),
            tof=physics.resample_to_fov(
                tof, tof_reconstructor.gtof).astype(np.float16),
            physics=stack,
            gt_sos=physics.resample_to_fov(sos, gt_grid).astype(np.float16),
            gt_atten=physics.resample_to_fov(
                attenuation, gt_grid).astype(np.float16),
            rec=receiver_data.astype(np.complex64),
            relative_residual=np.asarray(
                backprojector.last_resid, dtype=np.float32),
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        validate(path, record)
        elapsed = time.time() - started
        report.info(
            "[%d/%d] %s %.1fs elapsed=%.1fmin",
            number, len(missing), record["sample_id"],
            time.time() - sample_started, elapsed / 60.0)
    write_index(records, args.manifest)
    report.info("Generation complete: %d", len(missing))


if __name__ == "__main__":
    main()
