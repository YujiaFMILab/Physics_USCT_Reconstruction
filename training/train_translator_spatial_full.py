# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Resumable full-data spatial-loss fine-tuning of the RF translator.

The supplied raw-plus-translated image models are frozen. This public recipe
uses full-training Stage 1 on the 555 training acquisitions; checkpoint
selection uses full-train Stage 1 and all 120 validation acquisitions. The test
split is never loaded. The original RF-only translator checkpoint is untouched.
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
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from utils.spatial_training import (
    forward_case, load_case, load_frozen_model, save_atomic,
)
from utils import bp_features as physics
from utils.models import DriftUNet, UNet
from utils.paper_data import (
    PAPER_ROOT, require_conda_environment, samples_3d, sha256_file,
)
from utils.translation import TranslatorUNet
from utils.translation import MODEL_ROOT


def event(path: Path, kind: str, **fields) -> None:
    row = {"utc": datetime.now(timezone.utc).isoformat(), "event": kind, **fields}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps(row, allow_nan=False), flush=True)


def evaluate(records: list[dict], translator, stage1_models, stage2,
             backprojector, latent, device, log_path: Path, label: str) -> dict:
    translator.eval()
    values = []
    started = time.time()
    for index, record in enumerate(records, 1):
        case = load_case(record, device)
        with torch.no_grad():
            image, frequency = forward_case(
                translator, stage1_models[record["phantom_id"]], stage2,
                backprojector, case, latent)
        values.append({
            "sample_id": record["sample_id"],
            "phantom_id": record["phantom_id"],
            "sos_mae_m_per_s": float(image),
            "rf_frequency_loss": float(frequency),
        })
        del case, image, frequency
        if index % 10 == 0 or index == len(records):
            event(log_path, "validation_progress", label=label, done=index,
                  total=len(records), elapsed_seconds=round(time.time() - started, 1))
    return {
        "per_case": values,
        "mean_sos_mae_m_per_s": float(np.mean([v["sos_mae_m_per_s"] for v in values])),
        "mean_rf_frequency_loss": float(np.mean([v["rf_frequency_loss"] for v in values])),
    }


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--frequency-weight", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--run-name", default="spatial_full")
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.save_every < 1:
        raise ValueError("Epochs, patience and save interval must be positive")
    if not (0 < args.learning_rate < 1) or args.frequency_weight < 0:
        raise ValueError("Invalid optimizer or loss hyperparameters")
    if not re.fullmatch(r"[a-z0-9_]+", args.run_name):
        raise ValueError("Run name must contain only lowercase letters, digits and underscores")
    if args.continue_from and args.run_name == "spatial_full":
        raise ValueError("A continuation must use a separate run name")

    output = PAPER_ROOT / "model_weights" / "translator" / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / "last.pt", output / "best.pt"
    log_path = output / "progress.jsonl"
    config_path = output / "config.json"
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"No resumable checkpoint: {last_path}")
    elif any(path.exists() for path in (last_path, best_path, log_path, config_path)):
        raise FileExistsError("Spatial full output already exists; use --resume")

    train_records = samples_3d(("train",))
    validation_records = samples_3d(("validation",))
    if len(train_records) != 555 or len(validation_records) != 120:
        raise RuntimeError(f"Unexpected data sizes: {len(train_records)}, {len(validation_records)}")
    train_ids = {r["phantom_id"] for r in train_records}
    val_ids = {r["phantom_id"] for r in validation_records}
    if train_ids & val_ids:
        raise RuntimeError("Train/validation phantom leakage")

    split_path=PAPER_ROOT/"paper_split_seed20260909.json"
    stage1_root=MODEL_ROOT/"stage1"
    stage2_path=MODEL_ROOT/"stage2"/"seed0"/"best.pt"
    translator_path=PAPER_ROOT/"model_weights"/"translator"/"seed0"/"best.pt"
    config = {
        "purpose": "exploratory full spatial-loss translator fine-tuning",
        "test_split_accessed": False,
        "train_acquisitions": len(train_records),
        "validation_acquisitions": len(validation_records),
        "train_phantoms": len(train_ids),
        "validation_phantoms": len(val_ids),
        "split_sha256": sha256_file(split_path),
        "translator_initial_checkpoint": str(translator_path),
        "translator_initial_sha256": sha256_file(translator_path),
        "stage1_validation_sha256": sha256_file(stage1_root / "seed0" / "best.pt"),
        "stage2_checkpoint": str(stage2_path),
        "stage2_sha256": sha256_file(stage2_path),
        "stage1_train_policy": "full_train_model_no_crossfit",
        "stage1_validation_policy": "full_train",
        "loss": "foreground masked raw-GT SoS MAE / 5 + fixed-weight paired complex-DTFT RF loss",
        "validation_selection": "minimum full-validation SoS MAE; RF frequency loss <= 110% of initial",
        "drift_sampler": "one fixed latent; D4 median reserved for final paper evaluation",
        "epochs": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "learning_rate_schedule": "constant",
        "frequency_weight": args.frequency_weight,
        "save_every": args.save_every,
        "seed": 20261012,
    }
    parent = None
    parent_path = args.continue_from.resolve() if args.continue_from else None
    if parent_path is not None:
        parent = torch.load(parent_path, map_location="cpu", weights_only=False)
        if parent.get("config", {}).get("test_split_accessed", True):
            raise PermissionError(parent_path)
        if int(parent["next_index"]) != 0 or int(parent["epoch"]) >= args.epochs:
            raise ValueError("Continuation requires a completed epoch below the new cap")
        invariant_keys = set(config) - {"epochs", "patience", "save_every"}
        if any(parent["config"].get(key) != config[key] for key in invariant_keys):
            raise RuntimeError("Continuation data, models, loss, seed or optimizer changed")
        config["continued_from_checkpoint"] = str(parent_path)
        config["continued_from_sha256"] = sha256_file(parent_path)
        config["continued_from_epoch"] = int(parent["epoch"])
        config["run_name"] = args.run_name
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError("Run configuration or inputs changed; refusing resume")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.58)
    torch.manual_seed(config["seed"])
    train_model=load_frozen_model(stage1_root/"seed0"/"best.pt",UNet,cin=17)
    train_models={phantom:train_model for phantom in train_ids}
    validation_model = load_frozen_model(stage1_root / "seed0" / "best.pt", UNet, cin=17)
    validation_models = {phantom: validation_model for phantom in val_ids}
    stage2 = load_frozen_model(stage2_path, DriftUNet, cin=19)
    translator = TranslatorUNet().to(device)
    optimizer = torch.optim.AdamW(translator.parameters(), lr=args.learning_rate,
                                  weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    latent = torch.randn((1, 2, 256, 256), generator=generator, device=device)
    backprojector = physics.SeedBackprojector()
    started = time.time()

    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise RuntimeError("Checkpoint configuration mismatch")
        translator.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        epoch = int(state["epoch"])
        next_index = int(state["next_index"])
        best_mae = float(state["best_mae"])
        best_epoch = int(state["best_epoch"])
        stale = int(state["stale_epochs"])
        baseline_rf = float(state["baseline_rf"])
        global_step = int(state["global_step"])
        event(log_path, "resume", epoch=epoch, next_index=next_index,
              global_step=global_step, best_mae=best_mae)
        if stale >= args.patience:
            event(log_path, "already_early_stopped", best_epoch=best_epoch)
            return
    elif parent is not None:
        translator.load_state_dict(parent["model_state"])
        optimizer.load_state_dict(parent["optimizer_state"])
        epoch = int(parent["epoch"])
        next_index = 0
        best_mae = float(parent["best_mae"])
        best_epoch = int(parent["best_epoch"])
        stale = int(parent["stale_epochs"])
        baseline_rf = float(parent["baseline_rf"])
        global_step = int(parent["global_step"])
        if stale >= args.patience:
            raise ValueError("Parent run already met the continuation patience")
        parent_best_path = parent_path.parent / "best.pt"
        parent_best = torch.load(parent_best_path, map_location="cpu", weights_only=False)
        if int(parent_best["epoch"]) != best_epoch:
            raise RuntimeError("Parent best checkpoint and last checkpoint disagree")
        save_atomic({"model_state": parent_best["model_state"], "config": config,
                     "epoch": best_epoch, "validation": parent_best["validation"]},
                    best_path)
        (output / f"validation_epoch{best_epoch:03d}.json").write_text(
            json.dumps(parent_best["validation"], indent=2) + "\n")
        event(log_path, "continuation_start", pid=os.getpid(), from_epoch=epoch,
              global_step=global_step, best_epoch=best_epoch, best_mae=best_mae,
              baseline_rf=baseline_rf, parent_checkpoint=str(parent_path))
    else:
        original = torch.load(translator_path, map_location="cpu", weights_only=False)
        if original.get("provenance", {}).get("test_split_accessed", True):
            raise PermissionError(translator_path)
        translator.load_state_dict(original["model_state"])
        event(log_path, "start", pid=os.getpid(), **{
            key: config[key] for key in (
                "train_acquisitions", "validation_acquisitions", "epochs", "patience",
                "learning_rate", "frequency_weight")})
        baseline = evaluate(validation_records, translator, validation_models,
                            stage2, backprojector, latent, device, log_path, "baseline")
        baseline_rf = baseline["mean_rf_frequency_loss"]
        best_mae = baseline["mean_sos_mae_m_per_s"]
        best_epoch = 0
        stale = 0
        global_step = 0
        epoch, next_index = 0, 0
        (output / "validation_epoch000.json").write_text(
            json.dumps(baseline, indent=2) + "\n")
        save_atomic({"model_state": translator.state_dict(), "config": config,
                     "epoch": 0, "validation": baseline}, best_path)
        event(log_path, "baseline", sos_mae_m_per_s=best_mae,
              rf_frequency_loss=baseline_rf,
              elapsed_seconds=round(time.time() - started, 1))

    def save_last() -> None:
        save_atomic({
            "model_state": translator.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config, "epoch": epoch, "next_index": next_index,
            "best_mae": best_mae, "best_epoch": best_epoch,
            "stale_epochs": stale, "baseline_rf": baseline_rf,
            "global_step": global_step,
        }, last_path)

    save_last()
    for epoch in range(epoch, args.epochs):
        order = np.random.default_rng(config["seed"] + epoch).permutation(len(train_records))
        epoch_started = time.time()
        translator.eval()  # Preserve the pretrained GroupNorm U-Net inference behavior.
        for index in range(next_index, len(order)):
            record = train_records[int(order[index])]
            case = load_case(record, device)
            optimizer.zero_grad(set_to_none=True)
            image, frequency = forward_case(
                translator, train_models[record["phantom_id"]], stage2,
                backprojector, case, latent)
            total = image / 5.0 + args.frequency_weight * frequency
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(f"Non-finite loss at {record['sample_id']}")
            total.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0))
            if not np.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient at {record['sample_id']}")
            optimizer.step()
            global_step += 1
            next_index = index + 1
            if next_index % args.save_every == 0 or next_index == len(order):
                save_last()
                event(log_path, "train_progress", epoch=epoch + 1,
                      done=next_index, total=len(order), global_step=global_step,
                      sample_id=record["sample_id"],
                      sos_mae_m_per_s_before_step=float(image.detach()),
                      rf_frequency_loss_before_step=float(frequency.detach()),
                      grad_norm_before_clip=grad_norm,
                      elapsed_epoch_seconds=round(time.time() - epoch_started, 1))
            del case, image, frequency, total

        result = evaluate(validation_records, translator, validation_models,
                          stage2, backprojector, latent, device, log_path,
                          f"epoch_{epoch + 1:03d}")
        (output / f"validation_epoch{epoch + 1:03d}.json").write_text(
            json.dumps(result, indent=2) + "\n")
        mae = result["mean_sos_mae_m_per_s"]
        rf_loss = result["mean_rf_frequency_loss"]
        eligible = rf_loss <= 1.10 * baseline_rf
        improved = eligible and mae < best_mae
        if improved:
            best_mae = mae
            best_epoch = epoch + 1
            stale = 0
            save_atomic({"model_state": translator.state_dict(), "config": config,
                         "epoch": best_epoch, "validation": result}, best_path)
        else:
            stale += 1
        next_index = 0
        epoch = epoch + 1
        save_last()
        event(log_path, "epoch_complete", epoch=epoch,
              sos_mae_m_per_s=mae, rf_frequency_loss=rf_loss,
              rf_guardrail_passed=eligible, new_best=improved,
              best_epoch=best_epoch, best_mae=best_mae, stale_epochs=stale,
              elapsed_epoch_seconds=round(time.time() - epoch_started, 1),
              peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 3))
        if stale >= args.patience:
            event(log_path, "early_stop", epoch=epoch, best_epoch=best_epoch)
            break
    event(log_path, "finished", best_epoch=best_epoch, best_mae=best_mae,
          global_step=global_step, elapsed_seconds=round(time.time() - started, 1))


if __name__ == "__main__":
    main()
