#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Generate canonical round-one features for final 2D train/validation data.

The test split is deliberately not accepted by this runner. Each cache stores
TOF, both demodulation banks, raw SoS/attenuation targets, and compact complex
receiver-frequency data needed for the second unrolling step.
"""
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

# Freeze the canonical physics plan before importing the backend.
os.environ["USCT_FREQS"] = "0.9,1.1"
os.environ["USCT_EXCL"] = "63"
for _name in ("USCT_XFREQS", "USCT_DIFF", "USCT_KLP_FRAC"):
    os.environ.pop(_name, None)

from utils import bp_features as physics
from utils.paper_data import (
    DEFAULT_MANIFEST,
    PAPER_ROOT,
    feature_path,
    samples_2d,
    sha256_file,
    require_conda_environment,
)


CONFIG_PATH = PAPER_ROOT / "configs" / "final_2d.json"
LOG_PATH = PAPER_ROOT / "logs" / "generate_2d_round1.log"
INDEX_PATH = PAPER_ROOT / "features_2d" / "round1_index.json"
CACHE_SCHEMA = 1


def configure_logging() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("generate_2d_round1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_PATH, mode="a")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def load_rf(path: Path) -> tuple[np.ndarray, np.ndarray, str, float]:
    # RF precision is a hard contract: fp16 can overflow before reconstruction.
    # Do not silently fall back to any variable named full_dataset_fp16.
    data = sio.loadmat(path, variable_names=["full_dataset", "time"])
    if "full_dataset" not in data or "time" not in data:
        raise KeyError(
            f"Float32-or-better full_dataset/time variables missing from {path}")
    source = np.asarray(data["full_dataset"])
    if source.dtype.kind != "f" or source.dtype.itemsize < 4:
        raise TypeError(
            f"RF must be float32 or more precise, got {source.dtype} in {path}")
    selected = source[::2, :, ::4]
    if not np.isfinite(selected).all():
        raise FloatingPointError(f"RF contains NaN/Inf (possible overflow) in {path}")
    source_peak = float(np.max(np.abs(selected)))
    rf = np.ascontiguousarray(selected, dtype=np.float32)
    if not np.isfinite(rf).all():
        raise FloatingPointError(f"RF overflowed while converting to float32 in {path}")
    time_vector = data["time"].ravel().astype(np.float64)[::2]
    if rf.shape[1:] != (256, 64) or rf.shape[0] != time_vector.size:
        raise ValueError(f"Unexpected RF/time shape in {path}: {rf.shape}, {time_vector.shape}")
    return rf, time_vector, str(source.dtype), source_peak


def load_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = sio.loadmat(
        path, variable_names=["gt_sos_slice", "gt_atten_slice", "dx"])
    required = {"gt_sos_slice", "gt_atten_slice", "dx"}
    missing = required - data.keys()
    if missing:
        raise KeyError(f"Missing {sorted(missing)} in {path}")
    sos = data["gt_sos_slice"].astype(np.float64)
    attenuation = data["gt_atten_slice"].astype(np.float64)
    if sos.shape != attenuation.shape or sos.ndim != 2 or sos.shape[0] != sos.shape[1]:
        raise ValueError(f"Unexpected GT shapes in {path}: {sos.shape}, {attenuation.shape}")
    dx = float(np.asarray(data["dx"]).squeeze())
    grid = (np.arange(sos.shape[0]) - (sos.shape[0] - 1) / 2.0) * dx
    return sos, attenuation, grid


def validate_cache(path: Path, expected_id: str | None = None) -> None:
    with np.load(path, allow_pickle=False) as cache:
        required = {"sample_id", "split", "tof", "physics", "gt_sos", "gt_atten",
                    "rec", "relative_residual", "metadata_json"}
        missing = required - set(cache.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        actual_id = str(cache["sample_id"].item())
        if expected_id is not None and actual_id != expected_id:
            raise ValueError(f"Cache ID mismatch: {path}: {actual_id} != {expected_id}")
        expected_shapes = {
            "tof": (256, 256),
            "physics": (12, 256, 256),
            "gt_sos": (256, 256),
            "gt_atten": (256, 256),
            "rec": (64, 256, 2),
            "relative_residual": (2,),
        }
        for key, shape in expected_shapes.items():
            if cache[key].shape != shape:
                raise ValueError(f"Bad {key} shape in {path}: {cache[key].shape} != {shape}")
            if not np.isfinite(cache[key]).all():
                raise FloatingPointError(f"Non-finite {key} in {path}")
        if cache["physics"].dtype != np.float32:
            raise TypeError(f"Physics features must be float32 in {path}")
        # Frozen paper protocol: training labels remain float16. "Raw GT" in
        # experiment names means unblurred, not the original MAT-file dtype.
        if cache["gt_sos"].dtype != np.float16:
            raise TypeError(f"Cached SoS GT must be float16 in {path}")
        if cache["gt_atten"].dtype != np.float16:
            raise TypeError(f"Cached attenuation GT must be float16 in {path}")
        if cache["rec"].dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError(f"Frequency-domain RF must be complex64 or better in {path}")
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata["cache_schema"] != CACHE_SCHEMA:
            raise ValueError(f"Unsupported cache schema in {path}")
        precision = metadata.get("precision", {})
        if precision.get("rf_working") != "float32":
            raise TypeError(f"RF working precision is not float32 in {path}")
        if precision.get("dtft") != "complex128":
            raise TypeError(f"DTFT precision is not complex128 in {path}")
        if precision.get("cached_frequency_domain_rf") != "complex64":
            raise TypeError(f"Cached frequency-domain RF is not complex64 in {path}")


def save_cache_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_index(records: list[dict], manifest_path: Path) -> None:
    available = []
    for record in records:
        path = feature_path("round1", record)
        if path.is_file():
            validate_cache(path, record["sample_id"])
            available.append(record["sample_id"])
    payload = {
        "schema_version": 1,
        "cache_schema": CACHE_SCHEMA,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "config": str(CONFIG_PATH.resolve()),
        "config_sha256": sha256_file(CONFIG_PATH),
        "allowed_splits": ["train", "validation"],
        "test_split_accessed": False,
        "expected_counts": dict(Counter(record["split"] for record in records)),
        "available_count": len(available),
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
    INDEX_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation"),
                        default=("train", "validation"))
    parser.add_argument("--limit", type=int, default=None,
                        help="Generate only the first N missing caches (smoke testing).")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    logger = configure_logging()
    config = json.loads(CONFIG_PATH.read_text())
    expected_frequencies = np.asarray(config["physics"]["frequencies_mhz"]) * 1e6
    if not np.array_equal(physics.FREQS, expected_frequencies):
        raise RuntimeError(f"Frequency contract mismatch: {physics.FREQS}")
    records = samples_2d(args.splits, args.manifest)
    expected = config["data"]["expected_acquisitions"]
    counts = Counter(record["split"] for record in records)
    for split in args.splits:
        if counts[split] != expected[split]:
            raise RuntimeError(f"Manifest count mismatch for {split}: {counts[split]} != {expected[split]}")

    logger.info("Final 2D round-one cache: %s", dict(counts))
    logger.info("Manifest SHA256: %s", sha256_file(args.manifest))
    logger.info("TEST SPLIT LOCKED: this runner accepts train/validation only")

    missing = []
    for record in records:
        path = feature_path("round1", record)
        if path.is_file():
            validate_cache(path, record["sample_id"])
        else:
            missing.append(record)
    if args.verify_only:
        logger.info("Verified %d caches; %d missing", len(records) - len(missing), len(missing))
        write_index(records, args.manifest)
        return
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        missing = missing[:args.limit]
    if not missing:
        logger.info("All requested caches already exist and validate")
        write_index(records, args.manifest)
        return

    extractor = physics.WaterBackprojector()
    backprojector = physics.SeedBackprojector()
    tof_reconstructor = physics.TOFRecon()
    started = time.time()
    generated = 0
    for record in missing:
        sample_started = time.time()
        rf, time_vector, rf_source_dtype, rf_source_peak = load_rf(
            Path(record["rf_path"]))
        tof = tof_reconstructor(rf, time_vector)
        receiver_frequency_data = extractor.extract_rec(rf, time_vector)
        channels = backprojector(
            tof, tof_reconstructor.gtof, receiver_frequency_data,
            k_lp=(250.0, 500.0), lp_order=8)
        if len(channels) != 2 or any(channel.shape != (6, 481, 481) for channel in channels):
            raise RuntimeError(f"Unexpected physics result for {record['sample_id']}")
        # Cache layout is bank-major, frequency-major, component-major.
        feature_stack = np.stack([
            physics.resample_to_fov(channels[frequency][3 * bank + component], physics.x)
            for bank in range(2)
            for frequency in range(2)
            for component in range(3)
        ]).astype(np.float32)
        gt_sos, gt_atten, gt_grid = load_ground_truth(Path(record["gt_path"]))
        tof_out = physics.resample_to_fov(tof, tof_reconstructor.gtof).astype(np.float16)
        sos_out = physics.resample_to_fov(gt_sos, gt_grid).astype(np.float16)
        atten_out = physics.resample_to_fov(gt_atten, gt_grid).astype(np.float16)
        residual = np.asarray(backprojector.last_resid, dtype=np.float32)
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
                "rf_source": rf_source_dtype,
                "rf_working": "float32",
                "time_vector": "float64",
                "dtft": "complex128",
                "backprojection_internal": "complex64",
                "physics_features": "float32",
                "cached_frequency_domain_rf": "complex64",
                "cached_ground_truth_sos": "float16",
                "cached_ground_truth_attenuation": "float16",
                "ground_truth_semantics": "unblurred before any training-time target smoothing",
                "rf_source_peak_abs": rf_source_peak,
            },
        }
        output = feature_path("round1", record)
        save_cache_atomic(
            output,
            sample_id=np.asarray(record["sample_id"]),
            phantom_id=np.asarray(record["phantom_id"]),
            z_offset_voxels=np.asarray(record["z_offset_voxels"], dtype=np.int32),
            split=np.asarray(record["split"]),
            tof=tof_out,
            physics=feature_stack,
            gt_sos=sos_out,
            gt_atten=atten_out,
            rec=receiver_frequency_data.astype(np.complex64),
            relative_residual=residual,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        validate_cache(output, record["sample_id"])
        generated += 1
        elapsed = time.time() - started
        logger.info(
            "[%d/%d] %s | %.1f s/sample | elapsed %.1f min | residual %s",
            generated, len(missing), record["sample_id"],
            time.time() - sample_started, elapsed / 60.0,
            np.array2string(residual, precision=3),
        )
    write_index(records, args.manifest)
    logger.info("Generation complete: %d new caches", generated)


if __name__ == "__main__":
    main()
