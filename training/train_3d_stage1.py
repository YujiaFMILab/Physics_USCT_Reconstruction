# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train Stage 1 on 3D-acquisition features: scratch or clean 2D transfer."""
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
from torch.utils.data import DataLoader

from training.train_2d_stage1 import Stage1Dataset, save_torch_atomic
from utils.models import UNet, WIDTHS
from utils.paper_data import (
    DEFAULT_MANIFEST, MASK, PAPER_ROOT, require_conda_environment, samples_3d,
    sha256_file,
)
from utils.three_d import (
    CONFIG_PATH, SOS_SCALE, TRAINED_REGIMES, stage1_training_arrays,
    verify_initialization_artifact,
)

MODEL_ROOT = PAPER_ROOT / "model_weights" / "3d" / "transfer_comparison"
LOG_ROOT = PAPER_ROOT / "logs"


def main():
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", choices=TRAINED_REGIMES, required=True)
    parser.add_argument("--seed", type=int, choices=(0,), required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text())
    epochs = int(cfg["stage1"]["epochs"])
    lr = float(cfg["stage1"]["learning_rate"][args.regime])
    output = MODEL_ROOT / args.regime / "stage1" / f"seed{args.seed}"
    best_path, last_path = output / "best.pt", output / "last.pt"
    output.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if best_path.is_file() and not (args.resume or args.check_only):
        raise FileExistsError(best_path)
    log = (LOG_ROOT / f"train_3d_stage1_{args.regime}_seed{args.seed}.jsonl").open("a")

    def report(message: str, **fields):
        print(message, flush=True)
        log.write(json.dumps({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "message": message, **fields,
        }, sort_keys=True) + "\n")
        log.flush()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    train_records = samples_3d(("train",), args.manifest)
    validation_records = samples_3d(("validation",), args.manifest)
    records = train_records + validation_records
    inputs, targets, raw = stage1_training_arrays(records, blur_sigma=0.8)
    ntrain = len(train_records)
    expected = cfg["data"]["expected_acquisitions"]
    if (ntrain, len(validation_records)) != (expected["train"], expected["validation"]):
        raise RuntimeError("3D Stage-1 data-count mismatch")
    report("loaded 3D Stage-1 arrays", train=ntrain,
           validation=len(validation_records), test_split_accessed=False)

    model = UNet(cin=9, widths=WIDTHS).cuda()
    init_path = None
    init_hash = None
    if args.regime == "transfer":
        init_path = verify_initialization_artifact("stage1")
        state = torch.load(init_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"])
        init_hash = sha256_file(init_path)
    parameter_count = sum(p.numel() for p in model.parameters())
    if args.check_only:
        with torch.inference_mode():
            result = model(torch.from_numpy(inputs[:1].astype(np.float32)).cuda())
        if result.shape != (1, 1, 256, 256):
            raise RuntimeError(result.shape)
        report("check-only passed", regime=args.regime,
               initialization=str(init_path) if init_path else "random")
        return

    train_loader = DataLoader(
        Stage1Dataset(inputs, targets, np.arange(ntrain), True),
        batch_size=int(cfg["stage1"]["batch_size"]), shuffle=True,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(
        Stage1Dataset(inputs, targets, np.arange(ntrain, len(records)), False),
        batch_size=int(cfg["stage1"]["batch_size"]), shuffle=False,
        num_workers=min(args.workers, 2), pin_memory=True,
        persistent_workers=args.workers > 0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr,
        weight_decay=float(cfg["stage1"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg["stage1"]["scheduler"]["T_max_epochs"]),
        eta_min=float(cfg["stage1"]["scheduler"]["eta_min"]))
    if scheduler.T_max != epochs:
        raise RuntimeError("Stage-1 scheduler T_max must equal the 200-epoch budget")

    provenance = {
        "experiment": "final_3d_transfer_stage1",
        "regime": args.regime,
        "seed": args.seed,
        "initialization": str(init_path.resolve()) if init_path else "random",
        "initialization_sha256": init_hash,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "config": str(CONFIG_PATH.resolve()),
        "config_sha256": sha256_file(CONFIG_PATH),
        "train_sample_ids": [r["sample_id"] for r in train_records],
        "validation_sample_ids": [r["sample_id"] for r in validation_records],
        "target_blur_sigma_px": 0.8,
        "selection_metric": "raw_sos_mae",
        "scheduler": {"type": "CosineAnnealingLR", "T_max": epochs,
                      "eta_min": float(cfg["stage1"]["scheduler"]["eta_min"])},
        "runtime_environment": "ut",
        "test_split_accessed": False,
        "parameter_count": parameter_count,
    }
    start_epoch = 0
    best = float("inf")
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(last_path)
        saved = torch.load(last_path, map_location="cuda", weights_only=False)
        if saved["provenance"]["config_sha256"] != sha256_file(CONFIG_PATH):
            raise ValueError("Cannot resume after config change")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        if scheduler.T_max != epochs:
            raise RuntimeError("Resumed scheduler has the wrong T_max")
        start_epoch = int(saved["epoch"])
        best = float(saved["best_validation_mae_ms"])
    report("initialized 3D Stage 1", regime=args.regime, seed=args.seed,
           epochs=epochs, learning_rate=lr, scheduler_T_max=scheduler.T_max,
           initialization=provenance["initialization"], parameters=parameter_count,
           test_split_accessed=False)

    for epoch in range(start_epoch, epochs):
        started = time.time()
        model.train()
        l1_values, loss_values = [], []
        for condition, target, mask in train_loader:
            condition = condition.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            prediction = condition[:, :1] + model(condition)
            l1 = ((prediction - target).abs() * mask).sum() / mask.sum()
            from utils.paper_data import gdl
            loss = l1 + 2.0 * gdl(prediction, target, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            l1_values.append(float(l1.detach()))
            loss_values.append(float(loss.detach()))
        scheduler.step()

        model.eval()
        target_abs = raw_abs = 0.0
        pixels = 0
        offset = ntrain
        with torch.inference_mode():
            for condition, target, mask in val_loader:
                count = condition.shape[0]
                condition = condition.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                prediction = condition[:, :1] + model(condition)
                target_abs += float(((prediction - target).abs() * mask).sum())
                raw_target = torch.from_numpy(
                    raw[offset:offset + count].astype(np.float32)
                )[:, None].cuda(non_blocking=True)
                raw_abs += float(((prediction - raw_target).abs() * mask).sum())
                pixels += int(mask.sum())
                offset += count
        target_mae = target_abs / pixels * SOS_SCALE
        raw_mae = raw_abs / pixels * SOS_SCALE
        is_best = raw_mae < best
        if is_best:
            best = raw_mae
            save_torch_atomic({
                "model_state": model.state_dict(),
                "epoch": epoch + 1,
                "validation_training_target_sos_mae_ms": target_mae,
                "validation_raw_sos_mae_ms": raw_mae,
                "provenance": provenance,
            }, best_path)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            save_torch_atomic({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_validation_mae_ms": best,
                "provenance": provenance,
            }, last_path)
        report(
            f"epoch {epoch + 1:03d}/{epochs}",
            epoch=epoch + 1,
            train_l1_ms=float(np.mean(l1_values) * SOS_SCALE),
            train_total_normalized=float(np.mean(loss_values)),
            validation_training_target_sos_mae_ms=target_mae,
            validation_raw_sos_mae_ms=raw_mae,
            best_validation_mae_ms=best,
            best_saved=is_best,
            learning_rate=optimizer.param_groups[0]["lr"],
            elapsed_seconds=time.time() - started)
    report("3D Stage-1 training complete", regime=args.regime, seed=args.seed,
           best_checkpoint=str(best_path), best_validation_mae_ms=best)


if __name__ == "__main__":
    main()
