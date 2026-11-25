#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Frozen-checkpoint, test-only main reconstruction inference.

The test split is opened explicitly here and never used for model selection.
All feature caches are target-free and live beside, but never replace, the
train/validation caches. Run --phase features before --phase evaluate.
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

os.environ["USCT_FREQS"] = "0.9,1.1"
os.environ["USCT_EXCL"] = "63"
for name in ("USCT_XFREQS", "USCT_DIFF", "USCT_KLP_FRAC"):
    os.environ.pop(name, None)

import numpy as np
import torch

from utils.inference import D4, d4_median
from utils.metrics import METRICS, joint_metrics
from features.generate_2d_round1 import load_ground_truth as load_gt_2d, load_rf as load_rf_2d
from features.generate_3d_round1 import load_rf as load_rf_3d
from utils.feature_io import load_input as input_2d, cache_path as path_2d_r2
from utils.feature_io import save_atomic
from utils import bp_features as physics
from utils.models import DriftUNet, UNet
from utils.paper_data import (
    DEFAULT_MANIFEST, PAPER_ROOT, feature_path, feature_path_3d,
    physics_channel_indices, require_conda_environment, samples_2d,
    samples_3d, sha256_file,
)
from utils.three_d import (
    SOS_CENTER, SOS_SCALE, normalized_channels, resampled_ground_truth,
    stage1_input,
)
from utils.translation import (
    DECIMATED_T0, DECIMATED_T1, SOURCE_T0, SOURCE_T1, TIME_DECIMATION,
    TX_SKIP, MODEL_ROOT as AUG_MODEL_ROOT, TRANSLATOR_MODEL_ROOT,
    TranslatorUNet, acquisition_scale, augmented_round2_path,
    augmented_stage1_input, dead_transmitters, load_rf_array,
    translated_round1_path,
)

ROOT = PAPER_ROOT / "results" / "main_test"
PREDICTIONS = ROOT / "predictions"
GRID = np.linspace(-physics.FOV / 2, physics.FOV / 2, physics.NPIX)
ARMS = ("learned_2d", "raw_3d", "translated_3d")
SEEDS = (0,)  # One frozen model seed is distributed.

STAGE1 = {
    "learned_2d": PAPER_ROOT / "model_weights/2d/stage1.pt",
    "raw_3d": PAPER_ROOT / "model_weights/3d/stage1.pt",
    "translated_3d": PAPER_ROOT / "model_weights/translated_3d/stage1.pt",
}
STAGE2 = {
    "learned_2d": PAPER_ROOT / "model_weights/2d/stage2.pt",
    "raw_3d": PAPER_ROOT / "model_weights/3d/stage2.pt",
    "translated_3d": PAPER_ROOT / "model_weights/translated_3d/stage2.pt",
}


def records() -> list[tuple[dict, dict]]:
    two = samples_2d(("test",), DEFAULT_MANIFEST, allow_test=True)
    three = samples_3d(("test",), DEFAULT_MANIFEST, allow_test=True)
    if len(two) != 120 or len(three) != 120:
        raise RuntimeError(f"Expected 120 paired test cases, got {len(two)}, {len(three)}")
    if [r["sample_id"] for r in two] != [r["sample_id"] for r in three]:
        raise RuntimeError("Paired test order differs")
    if len({r["phantom_id"] for r in three}) != 30:
        raise RuntimeError("Expected 30 test phantoms")
    non_test = {
        r["sample_id"] for loader in (samples_2d, samples_3d)
        for r in loader(("train", "validation"), DEFAULT_MANIFEST)
    }
    if non_test.intersection(r["sample_id"] for r in three):
        raise PermissionError("Test IDs overlap training/validation")
    return list(zip(two, three))


def check_test_cache(path: Path, sample_id: str) -> bool:
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as cache:
        if str(cache["sample_id"].item()) != sample_id or str(cache["split"].item()) != "test":
            raise PermissionError(f"Non-test cache at {path}")
        meta = json.loads(str(cache["metadata_json"].item()))
        physics_keys = [key for key in ("physics", "raw_physics", "translated_physics")
                        if key in cache.files]
        if (meta.get("test_split_accessed") is not True or not physics_keys or
                any(not np.isfinite(cache[key]).all() for key in physics_keys)):
            raise PermissionError(f"Invalid test cache at {path}")
    return True


def stack_channels(channels) -> np.ndarray:
    stack = np.stack([
        physics.resample_to_fov(channels[f][3 * b + c], physics.x)
        for b in range(2) for f in range(2) for c in range(3)
    ]).astype(np.float32)
    if stack.shape != (12, 256, 256) or not np.isfinite(stack).all():
        raise FloatingPointError("Invalid physics features")
    return stack


def make_raw_round1(record: dict, modality: str, extractor, bp, tof_model) -> None:
    path = feature_path("round1", record) if modality == "2d" else feature_path_3d("round1", record)
    if check_test_cache(path, record["sample_id"]):
        return
    rf, tvec, source_dtype, peak = (
        load_rf_2d(Path(record["rf_path"])) if modality == "2d"
        else load_rf_3d(Path(record["rf_path"]))
    )
    tof = tof_model(rf, tvec)
    rec = extractor.extract_rec(rf, tvec).astype(np.complex64)
    channels = bp(tof, tof_model.gtof, rec, k_lp=(250.0, 500.0), lp_order=8)
    save_atomic(
        path, sample_id=np.asarray(record["sample_id"]), split=np.asarray("test"),
        tof=physics.resample_to_fov(tof, tof_model.gtof).astype(np.float16),
        physics=stack_channels(channels), rec=rec,
        relative_residual=np.asarray(bp.last_resid, dtype=np.float32),
        metadata_json=np.asarray(json.dumps({
            "schema_version": 1, "split": "test", "modality": modality,
            "sample_id": record["sample_id"], "rf_source_dtype": source_dtype,
            "rf_source_peak_abs": peak, "rf_working_dtype": "float32",
            "dtft_dtype": "complex128", "frequency_rf_dtype": "complex64",
            "prediction_kind": "frozen_test_inference", "test_split_accessed": True,
        }, sort_keys=True)),
    )
    check_test_cache(path, record["sample_id"])


def load_unet(path: Path, cin: int) -> UNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["provenance"].get("test_split_accessed") is not False:
        raise PermissionError(f"Checkpoint accessed test: {path}")
    model = UNet(cin=cin).cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    return model


def stage1_prediction(model: UNet, value: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        x = torch.from_numpy(value[None]).cuda()
        result = ((x[:, :1] + model(x))[0, 0].cpu().numpy()
                  * SOS_SCALE + SOS_CENTER).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite Stage-1 output")
    return result


def make_translated_round1(record: dict, translator: TranslatorUNet, translator_hash: str,
                           extractor, bp) -> None:
    path = translated_round1_path(record)
    if check_test_cache(path, record["sample_id"]):
        return
    rf3, time3, source_dtype = load_rf_array(Path(record["rf_path"]))
    crop = rf3[SOURCE_T0:SOURCE_T1]
    dead = dead_transmitters(crop) | TX_SKIP
    keep = np.asarray([tx for tx in range(64) if tx not in dead], dtype=np.int16)
    if len(keep) < 32:
        raise RuntimeError(f"Too few usable 3D transmitters: {record['sample_id']}")
    scale = acquisition_scale(crop, keep)
    x3 = np.ascontiguousarray(
        crop[:, :, keep].transpose(2, 1, 0)[:, :, ::TIME_DECIMATION]
        / np.float32(scale), dtype=np.float32)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(x3), 8):
            x = torch.from_numpy(x3[start:start + 8, None]).cuda()
            batches.append(translator(x)[:, 0].cpu().numpy().astype(np.float32))
    translated = np.concatenate(batches)
    full = np.ascontiguousarray(rf3[::2] / np.float32(scale), dtype=np.float32)
    for local, tx in enumerate(keep):
        full[DECIMATED_T0:DECIMATED_T1, :, tx] = translated[local].T
    with np.load(feature_path_3d("round1", record), allow_pickle=False) as raw:
        tof = raw["tof"].astype(np.float32)
    rec = extractor.extract_rec(full, time3[::2]).astype(np.complex64)
    channels = bp(tof, GRID, rec, k_lp=(250.0, 500.0), lp_order=8)
    save_atomic(
        path, sample_id=np.asarray(record["sample_id"]), split=np.asarray("test"),
        physics=stack_channels(channels), rec=rec,
        relative_residual=np.asarray(bp.last_resid, dtype=np.float32),
        metadata_json=np.asarray(json.dumps({
            "schema_version": 1, "split": "test", "sample_id": record["sample_id"],
            "translator_sha256": translator_hash, "translator_epoch": None,
            "rf_source_dtype": source_dtype, "rf_working_dtype": "float32",
            "transmitters_selected_from": "raw_3d_rf_only",
            "usable_transmitters": keep.tolist(), "scale_3d": scale,
            "test_split_accessed": True,
        }, sort_keys=True)),
    )
    check_test_cache(path, record["sample_id"])


def make_round2(record: dict, arm: str, model: UNet, bp) -> None:
    path = {
        "learned_2d": path_2d_r2("target_blur0p8", record),
        "raw_3d": feature_path_3d("round2", record, "transfer"),
        "translated_3d": augmented_round2_path(record),
    }[arm]
    if check_test_cache(path, record["sample_id"]):
        return
    if arm == "learned_2d":
        inputs, raw_rec = input_2d(record)
        prediction = stage1_prediction(model, inputs)
        sources = [("physics", raw_rec)]
    elif arm == "raw_3d":
        prediction = stage1_prediction(model, stage1_input(record))
        with np.load(feature_path_3d("round1", record), allow_pickle=False) as raw:
            sources = [("physics", raw["rec"].copy())]
    else:
        prediction = stage1_prediction(model, augmented_stage1_input(record))
        with np.load(feature_path_3d("round1", record), allow_pickle=False) as raw:
            raw_rec = raw["rec"].copy()
        with np.load(translated_round1_path(record), allow_pickle=False) as translated:
            translated_rec = translated["rec"].copy()
        sources = [("raw_physics", raw_rec), ("translated_physics", translated_rec)]
    arrays = {}
    for key, rec in sources:
        if rec.dtype != np.complex64:
            raise TypeError(f"Bad frequency-domain RF precision: {record['sample_id']}")
        arrays[key] = stack_channels(bp(prediction, GRID, rec, k_lp=(250.0, 500.0), lp_order=8))
        arrays[key + "_relative_residual"] = np.asarray(bp.last_resid, dtype=np.float32).copy()
    save_atomic(
        path, sample_id=np.asarray(record["sample_id"]), split=np.asarray("test"),
        stage1_prediction=prediction, **arrays,
        metadata_json=np.asarray(json.dumps({
            "schema_version": 1, "sample_id": record["sample_id"], "split": "test",
            "arm": arm, "prediction_kind": "full_train_model", "crossfit_fold": None,
            "prediction_checkpoint_sha256": sha256_file(STAGE1[arm]),
            "test_split_accessed": True,
        }, sort_keys=True)),
    )
    check_test_cache(path, record["sample_id"])


def generate_features(pairs: list[tuple[dict, dict]], limit: int | None) -> None:
    extractor = physics.WaterBackprojector()
    bp = physics.SeedBackprojector()
    tof_model = physics.TOFRecon()
    translator_path = PAPER_ROOT / "model_weights/translator/rf.pt"
    translator_ckpt = torch.load(translator_path, map_location="cpu", weights_only=False)
    if translator_ckpt["provenance"].get("test_split_accessed") is not False:
        raise PermissionError("Translator checkpoint accessed test")
    translator = TranslatorUNet().cuda().eval()
    translator.load_state_dict(translator_ckpt["model_state"])
    stage1 = {
        arm: load_unet(path, 17 if arm == "translated_3d" else 9)
        for arm, path in STAGE1.items()
    }
    selected = pairs if limit is None else pairs[:limit]
    started = time.time()
    for index, (two, three) in enumerate(selected, 1):
        make_raw_round1(two, "2d", extractor, bp, tof_model)
        make_raw_round1(three, "3d", extractor, bp, tof_model)
        make_translated_round1(three, translator, sha256_file(translator_path), extractor, bp)
        make_round2(two, "learned_2d", stage1["learned_2d"], bp)
        make_round2(three, "raw_3d", stage1["raw_3d"], bp)
        make_round2(three, "translated_3d", stage1["translated_3d"], bp)
        print(f"test features {index}/{len(selected)} {three['sample_id']} "
              f"elapsed={(time.time()-started)/60:.1f} min", flush=True)
    if limit is None:
        payload = {
            "schema_version": 1, "split": "test", "test_split_accessed": True,
            "acquisition_count": len(pairs), "phantom_count": 30,
            "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
            "stage1_checkpoints": {arm: {"path": str(path.resolve()),
                "sha256": sha256_file(path)} for arm, path in STAGE1.items()},
            "translator_checkpoint": str(translator_path.resolve()),
            "translator_sha256": sha256_file(translator_path),
            "translator_input_policy": "raw_3d_rf_only_transmitter_qc",
            "feature_precision": "float32; frequency-domain RF complex64",
            "sample_ids": [three["sample_id"] for _, three in pairs],
        }
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "feature_provenance.json").write_text(json.dumps(payload, indent=2) + "\n")


def condition(record: dict, arm: str) -> np.ndarray:
    path = {
        "learned_2d": path_2d_r2("target_blur0p8", record),
        "raw_3d": feature_path_3d("round2", record, "transfer"),
        "translated_3d": augmented_round2_path(record),
    }[arm]
    if not check_test_cache(path, record["sample_id"]):
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as cache:
        pred = cache["stage1_prediction"].astype(np.float32)
        if arm == "learned_2d":
            channels = cache["physics"].astype(np.float32)[
                physics_channel_indices(2, (0, 1), (0, 1))]
            std = channels.reshape(len(channels), -1).std(1)
            channels /= std[:, None, None]
        elif arm == "raw_3d":
            channels = normalized_channels(cache["physics"])
        else:
            channels = np.concatenate([
                normalized_channels(cache["raw_physics"]),
                normalized_channels(cache["translated_physics"])])
    return np.concatenate([((pred - SOS_CENTER) / SOS_SCALE)[None], channels]).astype(np.float32)


def load_gt(record: dict, arm: str) -> tuple[np.ndarray, np.ndarray]:
    if arm == "learned_2d":
        sos, attenuation, grid = load_gt_2d(Path(record["gt_path"]))
        return (physics.resample_to_fov(sos, grid).astype(np.float32),
                physics.resample_to_fov(attenuation, grid).astype(np.float32))
    return resampled_ground_truth(Path(record["gt_path"]))


def evaluate(pairs: list[tuple[dict, dict]]) -> None:
    feature_index = ROOT / "feature_provenance.json"
    if not feature_index.is_file():
        raise FileNotFoundError("Complete test feature generation first")
    gt = {arm: [load_gt(two if arm == "learned_2d" else three, arm)
                for two, three in pairs] for arm in ARMS}
    output = {"schema_version": 1, "split": "test", "test_split_accessed": True,
              "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
              "acquisition_count": len(pairs), "phantom_count": 30,
              "metric_protocol": {
                  "inference": "D4 8x1 inverse-transform pixelwise median",
                  "targets": "original MAT GT resampled float32",
                  "mask_radius_mm": 62.0, "independent_unit": "phantom",
              }, "arms": {}}
    for arm in ARMS:
        summaries = {}
        row_files = {}
        seed_rows = {}
        for seed in SEEDS:
            row_path = ROOT / f"{arm}_seed{seed}_rows.json"
            if row_path.exists():
                rows = json.loads(row_path.read_text())
                if [r["sample_id"] for r in rows] != [three["sample_id"] for _, three in pairs]:
                    raise RuntimeError(f"Stale test result at {row_path}")
            else:
                path = STAGE2[arm]
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                if checkpoint["provenance"].get("test_split_accessed") is not False:
                    raise PermissionError(f"Checkpoint accessed test: {path}")
                model = DriftUNet(cin=19 if arm == "translated_3d" else 11).cuda().eval()
                model.load_state_dict(checkpoint["model_state"])
                rows = []
                for index, (two, three) in enumerate(pairs):
                    record = two if arm == "learned_2d" else three
                    ps, pa, ss, aa = d4_median(
                        model, condition(record, arm),
                        seed * 1_000_000 + index * len(D4))
                    sos, atten = gt[arm][index]
                    rows.append({
                        "sample_id": record["sample_id"], "phantom_id": record["phantom_id"],
                        "z_offset_voxels": record["z_offset_voxels"],
                        **joint_metrics(ps, pa, sos, atten, ss, aa),
                    })
                    if seed == 0:
                        PREDICTIONS.mkdir(parents=True, exist_ok=True)
                        save_atomic(PREDICTIONS / f"{record['sample_id']}_{arm}.npz",
                                    sos=ps, attenuation=pa)
                    if (index + 1) % 20 == 0:
                        print(f"test {arm} seed{seed}: {index+1}/{len(pairs)}", flush=True)
                row_path.write_text(json.dumps(rows, indent=2) + "\n")
                del model
                torch.cuda.empty_cache()
            seed_rows[seed] = rows
            summaries[str(seed)] = {
                metric: float(np.mean([row[metric] for row in rows]))
                for metric in METRICS
            }
            row_files[str(seed)] = str(row_path.resolve())
        aggregate = {
            metric: {
                "mean": float(np.mean([summaries[str(s)][metric] for s in SEEDS])),
                "std_across_seeds": (float(np.std(
                    [summaries[str(s)][metric] for s in SEEDS], ddof=1))
                    if len(SEEDS)>1 else None),
            } for metric in METRICS
        }
        phantom_ids = np.asarray([row["phantom_id"] for row in seed_rows[0]])
        unique_phantoms = np.unique(phantom_ids)
        rng = np.random.default_rng(20260928)
        draws = rng.integers(
            0, len(unique_phantoms), size=(10000, len(unique_phantoms)))
        ci = {}
        for metric in ("sos_mae_ms", "sos_ms_ssim",
                       "attenuation_mae", "attenuation_ms_ssim"):
            per_case = np.mean(np.stack([
                np.asarray([row[metric] for row in seed_rows[seed]])
                for seed in SEEDS]), axis=0)
            per_phantom = np.asarray([
                per_case[phantom_ids == phantom].mean()
                for phantom in unique_phantoms])
            ci[metric] = [float(value) for value in
                          np.quantile(per_phantom[draws].mean(axis=1),
                                      (0.025, 0.975))]
        output["arms"][arm] = {
            "phantom_bootstrap_95ci": ci,
            "stage2_checkpoints": {
                str(seed): {"path": str((STAGE2[arm]).resolve()),
                    "sha256": sha256_file(STAGE2[arm])}
                for seed in SEEDS
            },
            "per_seed_summary": summaries,
            "aggregate_across_seeds": aggregate,
            "row_files": row_files,
        }
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "final_test_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    phantom_ids = np.asarray([three["phantom_id"] for _, three in pairs])
    unique_phantoms = np.unique(phantom_ids)
    rng = np.random.default_rng(20260928)
    draws = rng.integers(0, len(unique_phantoms),
                         size=(10000, len(unique_phantoms)))
    paired = {}
    for metric in ("sos_mae_ms", "sos_ms_ssim",
                   "attenuation_mae", "attenuation_ms_ssim"):
        values = {}
        for arm in ("raw_3d", "translated_3d"):
            values[arm] = np.mean(np.stack([
                np.asarray([row[metric] for row in json.loads(
                    (ROOT / f"{arm}_seed{seed}_rows.json").read_text())])
                for seed in SEEDS]), axis=0)
        difference = values["translated_3d"] - values["raw_3d"]
        per_phantom = np.asarray([
            difference[phantom_ids == phantom].mean()
            for phantom in unique_phantoms])
        paired[metric] = {
            "mean_delta": float(per_phantom.mean()),
            "phantom_bootstrap_95ci": [
                float(value) for value in np.quantile(
                    per_phantom[draws].mean(axis=1), (0.025, 0.975))],
            "better_phantoms": int(np.sum(
                per_phantom > 0 if "ssim" in metric else per_phantom < 0)),
        }
    output["paired_raw_plus_translated_minus_raw"] = {
        "independent_unit": "phantom", "bootstrap_replicates": 10000,
        "metrics": paired,
    }
    (ROOT / "final_test_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({arm: {
        key: output["arms"][arm]["aggregate_across_seeds"][key]
        for key in ("sos_mae_ms", "sos_ms_ssim", "attenuation_mae", "attenuation_ms_ssim")
    } for arm in ARMS}, indent=2))


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("features", "evaluate"), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and (args.phase != "features" or args.limit < 1):
        raise ValueError("--limit is available only for positive feature smoke tests")
    pairs = records()
    if args.phase == "features":
        generate_features(pairs, args.limit)
    else:
        evaluate(pairs)


if __name__ == "__main__":
    main()
