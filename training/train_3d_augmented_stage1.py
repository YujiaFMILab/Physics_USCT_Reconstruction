# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train raw-plus-translated 3D Stage 1 from the clean 2D prior."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from training.train_2d_stage1 import Stage1Dataset, save_torch_atomic
from utils.models import UNet, WIDTHS
from utils.paper_data import DEFAULT_MANIFEST, PAPER_ROOT, feature_path_3d, gdl, require_conda_environment, samples_3d, sha256_file
from utils.three_d import SOS_CENTER, SOS_SCALE, normalized_channels
from utils.translation import CONFIG_PATH, MODEL_ROOT, expand_prefix_state, translated_round1_path

LOG_ROOT = PAPER_ROOT / "logs"


def load_arrays(records, blur_sigma=0.8):
    inputs = np.empty((len(records), 17, 256, 256), dtype=np.float16)
    targets = np.empty((len(records), 256, 256), dtype=np.float16)
    raw_targets = np.empty((len(records), 256, 256), dtype=np.float16)
    for index, record in enumerate(records):
        raw_path = feature_path_3d("round1", record)
        translated_path = translated_round1_path(record)
        with np.load(raw_path, allow_pickle=False) as raw:
            tof = raw["tof"].astype(np.float32)
            raw_channels = normalized_channels(raw["physics"])
            sos = raw["gt_sos"].astype(np.float32)
        with np.load(translated_path, allow_pickle=False) as translated:
            translated_channels = normalized_channels(translated["physics"])
            metadata = json.loads(str(translated["metadata_json"].item()))
            if metadata["test_split_accessed"]:
                raise PermissionError(translated_path)
        inputs[index] = np.concatenate([
            ((tof - SOS_CENTER) / SOS_SCALE)[None], raw_channels, translated_channels]).astype(np.float16)
        target = gaussian_filter(sos, blur_sigma) if blur_sigma else sos
        targets[index] = ((target - SOS_CENTER) / SOS_SCALE).astype(np.float16)
        raw_targets[index] = ((sos - SOS_CENTER) / SOS_SCALE).astype(np.float16)
    return inputs, targets, raw_targets


def initialization(cfg, model, probe):
    entry = cfg["stage1"]["initialization_artifact"]
    path = PAPER_ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("Stage-1 initialization hash mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source_state = checkpoint["model_state"]
    expanded, keys = expand_prefix_state(model, source_state)
    if keys != ["enc.0.block.0.weight"]:
        raise RuntimeError(f"Unexpected expanded Stage-1 parameters: {keys}")
    model.load_state_dict(expanded)
    reference = UNet(cin=9, widths=WIDTHS).cuda().eval()
    reference.load_state_dict(source_state)
    model.eval()
    with torch.inference_mode():
        baseline = reference(probe[:, :9])
        augmented = model(probe)
    error = float((baseline - augmented).abs().max())
    del reference
    if error > 1e-6:
        raise RuntimeError(f"Zero-added Stage-1 equivalence failed: {error}")
    return path, error, keys


def main():
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(0,), required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(CONFIG_PATH.read_text())
    stage = cfg["stage1"]
    translated_index = PAPER_ROOT / "features_3d" / "translated" / "round1" / "index.json"
    translated = json.loads(translated_index.read_text())
    if not translated["generation_complete"] or translated["available_count"] != 675:
        raise RuntimeError("Incomplete translated Round-1 cache")
    if translated["config_sha256"] != sha256_file(CONFIG_PATH) or translated["test_split_accessed"]:
        raise PermissionError("Invalid translated Round-1 provenance")
    train_records = samples_3d(("train",), args.manifest)
    validation_records = samples_3d(("validation",), args.manifest)
    records = train_records + validation_records
    inputs, targets, raw_targets = load_arrays(records)
    ntrain = len(train_records)
    if (ntrain, len(validation_records)) != (555, 120):
        raise RuntimeError("Augmented Stage-1 count mismatch")
    output = MODEL_ROOT / "stage1" / f"seed{args.seed}"
    best_path, last_path = output / "best.pt", output / "last.pt"
    output.mkdir(parents=True, exist_ok=True)
    if best_path.is_file() and not (args.resume or args.check_only):
        raise FileExistsError(best_path)
    log = (LOG_ROOT / f"train_3d_augmented_stage1_seed{args.seed}.jsonl").open("a")

    def report(message, **fields):
        print(message, fields, flush=True)
        log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "message": message, **fields}, sort_keys=True) + "\n")
        log.flush()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = UNet(cin=17, widths=WIDTHS).cuda()
    probe = torch.from_numpy(inputs[:1].astype(np.float32)).cuda()
    init_path, equivalence_error, expanded_keys = initialization(cfg, model, probe)
    if args.check_only:
        with torch.inference_mode():
            result = probe[:, :1] + model(probe)
        if result.shape != (1, 1, 256, 256):
            raise RuntimeError(result.shape)
        report("augmented Stage-1 check-only passed", equivalence_max_abs=equivalence_error,
               expanded_keys=expanded_keys, test_split_accessed=False)
        return
    loader = DataLoader(Stage1Dataset(inputs, targets, np.arange(ntrain), True),
                        batch_size=int(stage["batch_size"]), shuffle=True,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0,
                        generator=torch.Generator().manual_seed(args.seed))
    validation_loader = DataLoader(
        Stage1Dataset(inputs, targets, np.arange(ntrain, len(records)), False),
        batch_size=int(stage["batch_size"]), shuffle=False,
        num_workers=min(args.workers, 2), pin_memory=True,
        persistent_workers=args.workers > 0)
    epochs = int(stage["epochs"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(stage["learning_rate"]),
                                  weight_decay=float(stage["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(stage["scheduler"]["T_max_epochs"]),
        eta_min=float(stage["scheduler"]["eta_min"]))
    if scheduler.T_max != epochs:
        raise RuntimeError("Augmented Stage-1 scheduler mismatch")
    provenance = {"experiment": "final_3d_raw_plus_translated_stage1", "seed": args.seed,
                  "manifest_sha256": sha256_file(args.manifest),
                  "config_sha256": sha256_file(CONFIG_PATH),
                  "translated_round1_index_sha256": sha256_file(translated_index),
                  "translator_sha256": translated["translator_sha256"],
                  "initialization": str(init_path.resolve()),
                  "initialization_sha256": sha256_file(init_path),
                  "input_order": ["tof", "raw_3d_8", "translated_8"],
                  "expanded_zero_parameters": expanded_keys,
                  "initial_equivalence_max_abs": equivalence_error,
                  "train_sample_ids": [r["sample_id"] for r in train_records],
                  "validation_sample_ids": [r["sample_id"] for r in validation_records],
                  "target_blur_sigma_px": 0.8, "selection_metric": "raw_sos_mae",
                  "scheduler": {"type": "CosineAnnealingLR", "T_max": epochs, "eta_min": 0.0},
                  "runtime_environment": "ut", "test_split_accessed": False}
    start_epoch = 0
    best = float("inf")
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(last_path)
        saved = torch.load(last_path, map_location="cuda", weights_only=False)
        if saved["provenance"]["config_sha256"] != sha256_file(CONFIG_PATH):
            raise ValueError("Cannot resume augmented Stage 1 after config change")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch = int(saved["epoch"])
        best = float(saved["best_validation_mae_ms"])
    mask_pixels = None
    report("initialized augmented Stage 1", seed=args.seed, train=ntrain,
           validation=len(validation_records), epochs=epochs,
           equivalence_max_abs=equivalence_error, test_split_accessed=False)
    for epoch in range(start_epoch, epochs):
        started = time.time()
        model.train()
        l1_values, loss_values = [], []
        for condition, target, mask in loader:
            condition, target, mask = condition.cuda(non_blocking=True), target.cuda(non_blocking=True), mask.cuda(non_blocking=True)
            prediction = condition[:, :1] + model(condition)
            l1 = ((prediction - target).abs() * mask).sum() / mask.sum()
            loss = l1 + 2.0 * gdl(prediction, target, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            l1_values.append(float(l1.detach()))
            loss_values.append(float(loss.detach()))
        scheduler.step()
        model.eval()
        raw_error = training_error = 0.0
        pixels = 0
        offset = ntrain
        with torch.inference_mode():
            for condition, target, mask in validation_loader:
                condition, target, mask = condition.cuda(), target.cuda(), mask.cuda()
                prediction = condition[:, :1] + model(condition)
                training_error += float(((prediction - target).abs() * mask).sum())
                batch = len(condition)
                raw = torch.from_numpy(raw_targets[offset:offset + batch].astype(np.float32)).cuda()[:, None]
                raw_error += float(((prediction - raw).abs() * mask).sum())
                pixels += int(mask.sum())
                offset += batch
        validation_raw = raw_error / pixels * SOS_SCALE
        validation_training = training_error / pixels * SOS_SCALE
        fields = {"epoch": epoch + 1, "train_l1_ms": float(np.mean(l1_values) * SOS_SCALE),
                  "train_total": float(np.mean(loss_values)),
                  "validation_raw_sos_mae_ms": validation_raw,
                  "validation_training_target_sos_mae_ms": validation_training,
                                   "learning_rate": optimizer.param_groups[0]["lr"],
                  "elapsed_seconds": time.time() - started}
        if validation_raw < best:
            best = validation_raw
            fields["best_saved"] = True
            save_torch_atomic({"model_state": model.state_dict(), "epoch": epoch + 1,
                               "validation_raw_sos_mae_ms": validation_raw,
                               "validation_training_target_sos_mae_ms": validation_training,
                               "provenance": provenance}, best_path)
        save_torch_atomic({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                           "scheduler_state": scheduler.state_dict(), "epoch": epoch + 1,
                           "best_validation_mae_ms": best, "provenance": provenance}, last_path)
        fields["best_validation_mae_ms"] = best
        report(f"epoch {epoch + 1:03d}/{epochs}", **fields)
    report("augmented Stage-1 training complete", seed=args.seed,
           best_checkpoint=str(best_path), best_validation_mae_ms=best)


if __name__ == "__main__":
    main()
