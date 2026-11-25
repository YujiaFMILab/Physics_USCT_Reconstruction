#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Evaluate frozen RF translators through the paper's 3D reconstruction arm.

The same raw-3D-only transmitter QC is used for validation and test. This is
inference only: neither the held-out test data nor these metrics select weights.
Per-case JSONL output can be resumed without changing checkpoint provenance.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from utils.inference import D4, d4_median
from utils.metrics import METRICS, joint_metrics
from utils.spatial_inference import condition_for_case
from utils.checkpoints import load_frozen_model
from utils import bp_features as physics
from utils.models import DriftUNet, UNet
from utils.paper_data import (
    DEFAULT_MANIFEST, PAPER_ROOT, feature_path_3d,
    require_conda_environment, samples_3d, sha256_file,
)
from utils.three_d import resampled_ground_truth
from utils.translation import (
    MODEL_ROOT as AUG_MODEL_ROOT, SOURCE_T0, SOURCE_T1, TIME_DECIMATION,
    TX_SKIP, TranslatorUNet, acquisition_scale, dead_transmitters,
    load_rf_array,
)

TRANSLATORS = {
    "original": PAPER_ROOT / "model_weights/translator/rf.pt",
    "epoch16": PAPER_ROOT / "model_weights/translator/spatial.pt",
}
STAGE1 = PAPER_ROOT / "model_weights/translated_3d/stage1.pt"
STAGE2 = PAPER_ROOT / "model_weights/translated_3d/stage2.pt"
SEEDS = (0,)

ROOT = PAPER_ROOT / "results/spatial_paper_protocol"


def load_paper_case(record: dict, device: torch.device) -> dict:
    """Match run_main_test.make_translated_round1's RF-only QC and scaling."""
    path = feature_path_3d("round1", record)
    with np.load(path, allow_pickle=False) as cache:
        if str(cache["sample_id"].item()) != record["sample_id"]:
            raise ValueError(f"Round-1 sample mismatch: {path}")
        if str(cache["split"].item()) != record["split"]:
            raise ValueError(f"Round-1 split mismatch: {path}")
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata.get("test_split_accessed") is not (record["split"] == "test"):
            raise PermissionError(f"Wrong Round-1 split provenance: {path}")
        tof = np.asarray(cache["tof"], dtype=np.float32)
        raw_features = np.asarray(cache["physics"], dtype=np.float32)
        raw_rec = np.asarray(cache["rec"], dtype=np.complex64)
    rf, time_vector, _ = load_rf_array(Path(record["rf_path"]))
    crop = rf[SOURCE_T0:SOURCE_T1]
    if crop.shape != (SOURCE_T1 - SOURCE_T0, 256, 64):
        raise ValueError(f"Unexpected 3D RF crop: {crop.shape}")
    dead = dead_transmitters(crop) | TX_SKIP
    keep = np.asarray([tx for tx in range(64) if tx not in dead], dtype=np.int16)
    if len(keep) < 32:
        raise RuntimeError(f"Too few usable transmitters: {record['sample_id']}")
    scale = acquisition_scale(crop, keep)
    x3 = np.ascontiguousarray(
        crop[:, :, keep].transpose(2, 1, 0)[:, :, ::TIME_DECIMATION]
        / np.float32(scale), dtype=np.float32)
    full = np.ascontiguousarray(rf[::TIME_DECIMATION] / np.float32(scale),
                                dtype=np.float32)
    if x3.shape != (len(keep), 256, 448) or full.shape != (1081, 256, 64):
        raise ValueError(f"Bad paper RF input: {x3.shape}, {full.shape}")
    return {
        "x3": torch.from_numpy(x3[:, None]).to(device),
        "keep": keep,
        "full": torch.from_numpy(full).to(device),
        "time": time_vector[::TIME_DECIMATION],
        "tof": torch.from_numpy(tof).to(device),
        "raw_features": torch.from_numpy(raw_features).to(device),
        "raw_rec": torch.from_numpy(raw_rec).to(device),
    }


def summarize(rows: list[dict], config: dict) -> dict:
    per_seed = {
        str(seed): {
            metric: float(np.mean([row["metrics_by_seed"][str(seed)][metric]
                                   for row in rows]))
            for metric in METRICS
        } for seed in SEEDS
    }
    aggregate = {
        metric: {
            "mean": float(np.mean([per_seed[str(seed)][metric] for seed in SEEDS])),
            "std_across_seeds": (float(np.std(
                [per_seed[str(seed)][metric] for seed in SEEDS], ddof=1))
                if len(SEEDS)>1 else None),
        } for metric in METRICS
    }
    return {
        **config,
        "acquisition_count": len(rows),
        "phantom_count": len({row["phantom_id"] for row in rows}),
        "per_seed_summary": per_seed,
        "aggregate_across_seeds": aggregate,
    }


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--translator", choices=tuple(TRANSLATORS), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    records = samples_3d((args.split,), DEFAULT_MANIFEST,
                         allow_test=args.split == "test")
    if len(records) != 120 or len({r["phantom_id"] for r in records}) != 30:
        raise RuntimeError(f"Unexpected {args.split} split size")
    translator_path = TRANSLATORS[args.translator]
    stage2_paths = {str(seed): STAGE2 for seed in SEEDS}
    config = {
        "schema_version": 1,
        "split": args.split,
        "test_split_accessed": args.split == "test",
        "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
        "translator_label": args.translator,
        "translator_checkpoint": str(translator_path.resolve()),
        "translator_sha256": sha256_file(translator_path),
        "stage1_checkpoint": str(STAGE1.resolve()),
        "stage1_sha256": sha256_file(STAGE1),
        "stage2_checkpoints": {seed: {"path": str(path.resolve()),
                                     "sha256": sha256_file(path)}
                               for seed, path in stage2_paths.items()},
        "input_policy": "raw_3d_rf_only_transmitter_qc; RF float32",
        "inference": "D4 8x1 inverse-transform pixelwise median",
        "target": "original MAT GT resampled float32",
        "metric": "62-mm mask; SoS MS-SSIM 1400-1600 m/s, 1500 exterior",
        "d4_seed_policy": "seed * 1000000 + case_index * 8",
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{args.split}_{args.translator}.jsonl"
    config_path = path.with_suffix(".config.json")
    summary_path = path.with_suffix(".summary.json")
    if path.exists() or config_path.exists():
        if not args.resume or not path.exists() or not config_path.exists():
            raise FileExistsError(f"Use --resume for existing output: {path}")
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError(f"Evaluation provenance changed: {config_path}")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if [r["sample_id"] for r in rows] != [r["sample_id"] for r in records[:len(rows)]]:
            raise RuntimeError(f"Result prefix does not match manifest: {path}")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        rows = []
    if len(rows) > len(records):
        raise RuntimeError(f"Too many output rows: {path}")

    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.40)
    translator_checkpoint = torch.load(translator_path, map_location="cpu",
                                       weights_only=False)
    provenance = translator_checkpoint.get("config", translator_checkpoint.get("provenance", {}))
    if provenance.get("test_split_accessed") is not False:
        raise PermissionError(f"Translator checkpoint accessed test: {translator_path}")
    expected_epoch = {"original": 30, "epoch8": 8, "epoch16": 16}[args.translator]
    if translator_checkpoint["epoch"] != expected_epoch:
        raise RuntimeError(f"Wrong translator epoch: {translator_path}")
    translator = TranslatorUNet().to(device).eval()
    translator.load_state_dict(translator_checkpoint["model_state"])
    stage1 = load_frozen_model(STAGE1, UNet, cin=17)
    stage2 = {seed: load_frozen_model(path, DriftUNet, cin=19)
              for seed, path in stage2_paths.items()}
    backprojector = physics.SeedBackprojector()
    started = time.time()
    for index in range(len(rows), len(records)):
        record = records[index]
        case = load_paper_case(record, device)
        condition = condition_for_case(translator, stage1, backprojector, case)
        sos, attenuation = resampled_ground_truth(Path(record["gt_path"]))
        metrics_by_seed = {}
        for seed in SEEDS:
            predicted_sos, predicted_attenuation, sos_samples, attenuation_samples = d4_median(
                stage2[str(seed)], condition, seed * 1_000_000 + index * len(D4))
            metrics_by_seed[str(seed)] = joint_metrics(
                predicted_sos, predicted_attenuation, sos, attenuation,
                sos_samples, attenuation_samples)
        row = {"sample_id": record["sample_id"],
               "phantom_id": record["phantom_id"],
               "z_offset_voxels": record["z_offset_voxels"],
               "metrics_by_seed": metrics_by_seed}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
        rows.append(row)
        if (index + 1) % 10 == 0:
            print(json.dumps({"split": args.split, "translator": args.translator,
                              "done": index + 1, "total": len(records),
                              "mean_sos_ms_ssim": summarize(rows, config)
                              ["aggregate_across_seeds"]["sos_ms_ssim"]["mean"],
                              "elapsed_s": round(time.time() - started, 1)}), flush=True)
        del case, condition
    summary = summarize(rows, config)
    summary["elapsed_this_invocation_s"] = round(time.time() - started, 1)
    summary["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"finished": str(path),
                      "sos_mae_ms": summary["aggregate_across_seeds"]["sos_mae_ms"]["mean"],
                      "sos_ms_ssim": summary["aggregate_across_seeds"]["sos_ms_ssim"]["mean"]}),
          flush=True)


if __name__ == "__main__":
    main()
