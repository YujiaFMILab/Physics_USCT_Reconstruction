# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Build float32 paired RF caches for the paper 3D-to-2D translator."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from utils.paper_data import DEFAULT_MANIFEST, PAPER_ROOT, require_conda_environment, sha256_file
from utils.translation import (
    CONFIG_PATH, NT, TRANSLATOR_CACHE, load_normalized_pair,
    translator_cache_path, translator_records,
)

INDEX_PATH = TRANSLATOR_CACHE / "index.json"
LOG_PATH = PAPER_ROOT / "logs" / "build_translator_cache.jsonl"


def save_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate(path: Path, record: dict) -> None:
    with np.load(path, allow_pickle=False) as cache:
        required = {"sample_id", "split", "x3", "x2", "tx", "dead", "s3", "s2", "metadata_json"}
        missing = required - set(cache.files)
        if missing:
            raise ValueError(f"{path} missing {sorted(missing)}")
        if str(cache["sample_id"].item()) != record["sample_id"]:
            raise ValueError(f"Sample mismatch in {path}")
        if str(cache["split"].item()) != record["split"]:
            raise ValueError(f"Split mismatch in {path}")
        x3, x2, tx = cache["x3"], cache["x2"], cache["tx"]
        if x3.dtype != np.float32 or x2.dtype != np.float32:
            raise TypeError(f"Translator RF cache must be float32: {path}")
        if x3.shape != x2.shape or x3.shape != (len(tx), 256, NT):
            raise ValueError(f"Bad translator cache shape in {path}: {x3.shape}, {x2.shape}")
        if tx.dtype != np.int16 or len(tx) < 32 or len(np.unique(tx)) != len(tx):
            raise TypeError(f"Bad transmitter list in {path}")
        if not np.isfinite(x3).all() or not np.isfinite(x2).all():
            raise FloatingPointError(f"Non-finite translator RF in {path}")
        if not (float(cache["s3"]) > 0 and float(cache["s2"]) > 0):
            raise FloatingPointError(f"Invalid scales in {path}")
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata["test_split_accessed"] or metadata["rf_cache_dtype"] != "float32":
            raise PermissionError(f"Invalid translator cache provenance: {path}")


def write_index(records: list[dict], manifest: Path) -> None:
    available = []
    counts = Counter()
    transmitter_samples = 0
    for record in records:
        path = translator_cache_path(record)
        if path.is_file():
            validate(path, record)
            with np.load(path, allow_pickle=False) as cache:
                transmitter_samples += len(cache["tx"])
            available.append(record["sample_id"])
            counts[record["split"]] += 1
    payload = {
        "schema_version": 1,
        "manifest_sha256": sha256_file(manifest),
        "config_sha256": sha256_file(CONFIG_PATH),
        "allowed_splits": ["train", "validation"],
        "expected_counts": dict(Counter(r["split"] for r in records)),
        "present_counts": dict(counts),
        "expected_count": len(records),
        "available_count": len(available),
        "missing_count": len(records) - len(available),
        "transmitter_sample_count": transmitter_samples,
        "generation_complete": len(available) == len(records),
        "rf_source_minimum_dtype": "float32",
        "rf_working_dtype": "float32",
        "rf_cache_dtype": "float32",
        "crop_source_indices": [1264, 2160],
        "time_decimation": 2,
        "samples_per_trace": NT,
        "available_sample_ids": available,
        "test_split_accessed": False,
    }
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    records = translator_records(("train", "validation"), args.manifest)
    expected = json.loads(CONFIG_PATH.read_text())["data"]["expected_acquisitions"]
    counts = Counter(r["split"] for r in records)
    if (counts["train"], counts["validation"]) != (expected["train"], expected["validation"]):
        raise RuntimeError(f"Translator manifest count mismatch: {counts}")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a")

    def report(message: str, **fields) -> None:
        payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": message, **fields}
        print(message, fields, flush=True)
        log.write(json.dumps(payload, sort_keys=True) + "\n")
        log.flush()

    missing = []
    for record in records:
        path = translator_cache_path(record)
        if path.is_file():
            validate(path, record)
        else:
            missing.append(record)
    write_index(records, args.manifest)
    report("audited translator caches", valid=len(records) - len(missing), missing=len(missing),
           train=counts["train"], validation=counts["validation"], test_split_accessed=False)
    if args.verify_only:
        return
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        missing = missing[:args.limit]
    started = time.time()
    for number, record in enumerate(missing, 1):
        sample_started = time.time()
        x3, x2, keep, dead, s3, s2, time3, time2, dtype3, dtype2 = load_normalized_pair(record)
        metadata = {
            "schema_version": 1,
            "sample_id": record["sample_id"],
            "phantom_id": record["phantom_id"],
            "z_offset_voxels": record["z_offset_voxels"],
            "split": record["split"],
            "rf_3d_path": record["rf_3d_path"],
            "rf_2d_path": record["rf_2d_path"],
            "rf_3d_source_dtype": dtype3,
            "rf_2d_source_dtype": dtype2,
            "rf_working_dtype": "float32",
            "rf_cache_dtype": "float32",
            "normalization": "per-acquisition median acceptance-trace peak",
            "scale_3d": s3,
            "scale_2d": s2,
            "crop_source_indices": [1264, 2160],
            "time_decimation": 2,
            "time3_start_seconds": float(time3[0]),
            "time2_start_seconds": float(time2[0]),
            "time_index_alignment": "same sample index; stored time vectors offset by approximately 1.667 us",
            "test_split_accessed": False,
        }
        path = translator_cache_path(record)
        save_atomic(path,
            sample_id=np.asarray(record["sample_id"]), split=np.asarray(record["split"]),
            phantom_id=np.asarray(record["phantom_id"]),
            z_offset_voxels=np.asarray(record["z_offset_voxels"], dtype=np.int32),
            x3=x3, x2=x2, tx=keep, dead=dead,
            s3=np.asarray(s3, dtype=np.float64), s2=np.asarray(s2, dtype=np.float64),
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
        validate(path, record)
        report("built translator cache", number=number, total=len(missing),
               sample_id=record["sample_id"], transmitters=len(keep),
               sample_seconds=time.time() - sample_started,
               elapsed_minutes=(time.time() - started) / 60.0)
    write_index(records, args.manifest)
    report("translator cache generation complete", generated=len(missing), total=len(records),
           test_split_accessed=False)


if __name__ == "__main__":
    main()
