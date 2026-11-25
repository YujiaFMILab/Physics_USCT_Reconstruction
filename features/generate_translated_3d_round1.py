# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Generate translated RF and Round-1 physics while retaining raw RF outside the crop."""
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
import torch

os.environ["USCT_FREQS"] = "0.9,1.1"
os.environ["USCT_EXCL"] = "63"
for name in ("USCT_XFREQS", "USCT_DIFF", "USCT_KLP_FRAC"):
    os.environ.pop(name, None)

from utils import bp_features as physics
from utils.paper_data import DEFAULT_MANIFEST, PAPER_ROOT, feature_path_3d, require_conda_environment, samples_3d, sha256_file
from utils.translation import (
    CONFIG_PATH, DECIMATED_T0, DECIMATED_T1, TRANSLATED_R1,
    TRANSLATOR_CACHE, TRANSLATOR_MODEL_ROOT, TranslatorUNet,
    load_rf_array, translated_round1_path, translator_cache_path,
)

INDEX_PATH = TRANSLATED_R1 / "index.json"
LOG_PATH = PAPER_ROOT / "logs" / "generate_translated_3d_round1.jsonl"
GRID = np.linspace(-physics.FOV / 2, physics.FOV / 2, physics.NPIX)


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


def validate(path: Path, record: dict, translator_hash: str) -> None:
    with np.load(path, allow_pickle=False) as cache:
        required = {"sample_id", "split", "physics", "rec", "relative_residual", "metadata_json"}
        missing = required - set(cache.files)
        if missing:
            raise ValueError(f"{path} missing {sorted(missing)}")
        if str(cache["sample_id"].item()) != record["sample_id"] or str(cache["split"].item()) != record["split"]:
            raise ValueError(f"Identity mismatch in {path}")
        if cache["physics"].shape != (12, 256, 256) or cache["physics"].dtype != np.float32:
            raise TypeError(f"Bad translated physics in {path}")
        if cache["rec"].shape != (64, 256, 2) or cache["rec"].dtype != np.complex64:
            raise TypeError(f"Bad translated receiver data in {path}")
        if not np.isfinite(cache["physics"]).all() or not np.isfinite(cache["rec"]).all():
            raise FloatingPointError(f"Non-finite translated data in {path}")
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata["translator_sha256"] != translator_hash or metadata["test_split_accessed"]:
            raise PermissionError(f"Invalid translated provenance in {path}")
        if metadata["rf_working_dtype"] != "float32":
            raise TypeError(f"Translated RF precision violation in {path}")


def write_index(records, manifest, translator_path, translator_hash):
    present = []
    counts = Counter()
    for record in records:
        path = translated_round1_path(record)
        if path.is_file():
            validate(path, record, translator_hash)
            present.append(record["sample_id"])
            counts[record["split"]] += 1
    payload = {"schema_version": 1, "manifest_sha256": sha256_file(manifest),
               "config_sha256": sha256_file(CONFIG_PATH),
               "translator_checkpoint": str(translator_path.resolve()),
               "translator_sha256": translator_hash,
               "translator_cache_index_sha256": sha256_file(TRANSLATOR_CACHE / "index.json"),
               "expected_counts": dict(Counter(r["split"] for r in records)),
               "present_counts": dict(counts), "expected_count": len(records),
               "available_count": len(present), "missing_count": len(records) - len(present),
               "generation_complete": len(present) == len(records),
               "waveform_policy": "translated crop spliced into normalized full raw 3D RF",
               "outside_crop": "normalized raw 3D RF", "rf_working_dtype": "float32",
               "available_sample_ids": present, "test_split_accessed": False}
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    records = samples_3d(("train", "validation"), args.manifest)
    if len(records) != 675:
        raise RuntimeError("Expected 675 train/validation 3D acquisitions")
    translator_path = TRANSLATOR_MODEL_ROOT / "seed0" / "best.pt"
    if not translator_path.exists():
        translator_path = PAPER_ROOT / "model_weights/translator/rf.pt"
    checkpoint = torch.load(translator_path, map_location="cpu", weights_only=False)
    if checkpoint["provenance"]["test_split_accessed"]:
        raise PermissionError("Translator checkpoint accessed test")
    translator_hash = sha256_file(translator_path)
    model = TranslatorUNet().cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a")

    def report(message, **fields):
        payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": message, **fields}
        print(message, fields, flush=True)
        log.write(json.dumps(payload, sort_keys=True) + "\n")
        log.flush()

    missing = []
    for record in records:
        path = translated_round1_path(record)
        if path.is_file():
            validate(path, record, translator_hash)
        else:
            missing.append(record)
    write_index(records, args.manifest, translator_path, translator_hash)
    report("audited translated Round-1", valid=len(records) - len(missing), missing=len(missing),
           test_split_accessed=False)
    if args.verify_only:
        return
    if args.limit is not None:
        missing = missing[:args.limit]
    extractor = physics.WaterBackprojector()
    backprojector = physics.SeedBackprojector()
    started = time.time()
    for number, record in enumerate(missing, 1):
        with np.load(translator_cache_path(record), allow_pickle=False) as cache:
            x3 = cache["x3"].copy()
            keep = cache["tx"].astype(np.int64)
            scale3 = float(cache["s3"])
        translated_batches = []
        with torch.inference_mode():
            for start in range(0, len(x3), 8):
                tensor = torch.from_numpy(x3[start:start + 8, None]).cuda()
                translated_batches.append(model(tensor)[:, 0].cpu().numpy().astype(np.float32))
        translated = np.concatenate(translated_batches)
        rf3, time3, source_dtype = load_rf_array(Path(record["rf_path"]))
        full = np.ascontiguousarray(rf3[::2] / np.float32(scale3), dtype=np.float32)
        time_decimated = time3[::2]
        if full.shape != (1081, 256, 64):
            raise ValueError(f"Unexpected decimated full RF shape {full.shape}")
        for local, tx in enumerate(keep):
            full[DECIMATED_T0:DECIMATED_T1, :, tx] = translated[local].T
        receiver_data = extractor.extract_rec(full, time_decimated)
        raw_path = feature_path_3d("round1", record)
        with np.load(raw_path, allow_pickle=False) as raw:
            tof = raw["tof"].astype(np.float32)
        channels = backprojector(tof, GRID, receiver_data, k_lp=(250.0, 500.0), lp_order=8)
        stack = np.stack([physics.resample_to_fov(channels[f][3 * bank + component], physics.x)
                          for bank in range(2) for f in range(2) for component in range(3)]).astype(np.float32)
        metadata = {"schema_version": 1, "sample_id": record["sample_id"],
                    "phantom_id": record["phantom_id"], "split": record["split"],
                    "translator_checkpoint": str(translator_path.resolve()),
                    "translator_sha256": translator_hash,
                    "translator_epoch": int(checkpoint["epoch"]),
                    "translator_cache": str(translator_cache_path(record).resolve()),
                    "source_3d_rf_dtype": source_dtype, "rf_working_dtype": "float32",
                    "translated_waveform_dtype": "float32", "dtft_dtype": "complex128",
                    "cached_frequency_domain_rf_dtype": "complex64",
                    "splice_decimated_indices": [DECIMATED_T0, DECIMATED_T1],
                    "outside_splice": "normalized raw 3D RF",
                    "tof_source": str(raw_path.resolve()), "frequencies_mhz": [0.9, 1.1],
                    "cutoffs_cycles_per_m": [250.0, 500.0],
                    "test_split_accessed": False}
        path = translated_round1_path(record)
        save_atomic(path, sample_id=np.asarray(record["sample_id"]),
                    split=np.asarray(record["split"]),
                    physics=stack, rec=receiver_data.astype(np.complex64),
                    relative_residual=np.asarray(backprojector.last_resid, dtype=np.float32),
                    metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
        validate(path, record, translator_hash)
        report("generated translated Round-1", number=number, total=len(missing),
               sample_id=record["sample_id"], elapsed_minutes=(time.time() - started) / 60.0)
    write_index(records, args.manifest, translator_path, translator_hash)
    report("translated Round-1 generation complete", count=len(records), test_split_accessed=False)


if __name__ == "__main__":
    main()
