#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Train joint breast/arm Stage 1 from scratch with raw arm SoS targets."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

PAPER = Path(__file__).resolve().parents[1]
SIM = PAPER.parent
ARM = Path(__file__).resolve().parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER))
from utils.models import UNet
from utils.paper_data import MASK,gdl
from arm.common import BPDS,GT_BLUR_V2,LAM_GDL,WIDTHS,N_HELDOUT,SEL,load_all_v2



def load_arm_raw() -> tuple[np.ndarray, np.ndarray]:
    files = sorted(Path(os.environ.get("USCT_ARM_FEATURES",str(ARM/"features"))).glob("arm_*.npz"))
    if len(files) != 280:
        raise ValueError(f"Expected 280 arm features, found {len(files)}")
    inputs, targets = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            tof = (z["tof"].astype(np.float32) - 1500.0) / 50.0
            g = z["g"].astype(np.float32)
            gt = z["gt"].astype(np.float32)
        scales = g.reshape(g.shape[0], -1).std(axis=1)
        if not np.isfinite(g).all() or np.any(scales <= 1e-12):
            raise ValueError(f"Invalid arm feature: {path}")
        g /= scales[:, None, None] + 1e-12
        target = gaussian_filter(gt, GT_BLUR_V2)
        inputs.append(np.concatenate([tof[None], g]).astype(np.float16))
        targets.append(((target - 1500.0) / 50.0).astype(np.float16))
    return np.stack(inputs), np.stack(targets)


@torch.inference_mode()
def validation(model: UNet, features: np.ndarray, targets: np.ndarray,
               indices: np.ndarray, arm_start: int) -> dict:
    model.eval()
    fov = torch.from_numpy(MASK).cuda() > 0
    breast, arm, bone_ring, nonbone = [], [], [], []
    channels = [0] + [1 + i for i in SEL]
    for index in indices:
        x = torch.from_numpy(np.ascontiguousarray(
            features[index, channels], dtype=np.float32))[None].cuda()
        gt = torch.from_numpy(targets[index].astype(np.float32)).cuda()
        pred = x[:, 0] + model(x)[:, 0]
        error = (pred[0] - gt).abs() * 50.0
        if index < arm_start:
            breast.append(float(error[fov].mean()))
        else:
            arm.append(float(error[fov].mean()))
            raw_gt = gt * 50.0 + 1500.0
            ring = fov & (raw_gt > 1700.0)
            bone_ring.append(float((pred[0] * 50.0 + 1500.0)[ring].mean()))
            nonbone.append(float(error[fov & ~ring].mean()))
    return {
        "breast_mae_ms": float(np.mean(breast)),
        "arm_raw_mae_ms": float(np.mean(arm)),
        "arm_nonbone_mae_ms": float(np.mean(nonbone)),
        "arm_bone_ring_prediction_mean_ms": float(np.mean(bone_ring)),
        "selection_score_ms": float((np.mean(breast) + np.mean(arm)) / 2.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Stage-1 training requires CUDA")
    torch.manual_seed(0)
    np.random.seed(0)
    HERE.mkdir(parents=True, exist_ok=True)
    print("Loading breast Stage-1 features", flush=True)
    breast_x, breast_y = load_all_v2()
    print("Loading raw arm Stage-1 features", flush=True)
    arm_x, arm_y = load_arm_raw()
    nb, na = len(breast_x), len(arm_x)
    x = np.concatenate([breast_x, arm_x])
    y = np.concatenate([breast_y, arm_y])
    train_idx = np.concatenate([
        np.arange(nb - N_HELDOUT),
        np.tile(nb + np.arange(na - 30), 4),
    ])
    val_idx = np.concatenate([
        np.arange(nb - N_HELDOUT, nb)[:24],
        (nb + np.arange(na - 30, na))[:24],
    ])
    channels = [0] + [1 + i for i in SEL]
    selected = np.ascontiguousarray(x[:, channels])
    train_loader = DataLoader(BPDS(selected, y, train_idx, True),
                              batch_size=16, shuffle=True, num_workers=4,
                              pin_memory=True, persistent_workers=True)
    model = UNet(cin=len(channels), widths=WIDTHS, cout=1).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    start_epoch, best = 0, float("inf")
    last_path = HERE / "stage1_last.pt"
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["planned_epochs"] != args.epochs:
            raise ValueError("Resume requires the original scheduler horizon")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best = state["epoch"], state["best_score_ms"]
        print(f"Resumed at epoch {start_epoch}", flush=True)
    history_path = HERE / "stage1_history.jsonl"
    for epoch in range(start_epoch, args.epochs):
        model.train()
        losses = []
        for xb, yb, mb in train_loader:
            xb, yb, mb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True), mb.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = xb[:, :1] + model(xb)[:, :1]
            loss = ((pred - yb[:, :1]).abs() * mb).sum() / mb.sum()
            loss = loss + LAM_GDL * gdl(pred, yb[:, :1], mb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite Stage-1 loss at epoch {epoch+1}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        record = validation(model, x, y, val_idx, nb)
        record.update(epoch=epoch + 1, train_loss=float(np.mean(losses)),
                      learning_rate=float(scheduler.get_last_lr()[0]))
        with history_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if record["selection_score_ms"] < best:
            best = record["selection_score_ms"]
            torch.save(model.state_dict(), HERE / "stage1_best.pt")
            record["saved_best"] = True
        torch.save({"epoch": epoch + 1, "planned_epochs": args.epochs,
                    "best_score_ms": best, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict()}, last_path)
        if (epoch + 1) % 5 == 0 or epoch == start_epoch:
            print(f"ep{epoch+1:03d}/{args.epochs} loss={record['train_loss']:.3f} "
                  f"breast={record['breast_mae_ms']:.2f} "
                  f"arm={record['arm_raw_mae_ms']:.2f} "
                  f"bone_pred={record['arm_bone_ring_prediction_mean_ms']:.0f} "
                  f"best={best:.2f}", flush=True)
    print("Stage-1 raw joint adaptation complete", flush=True)


if __name__ == "__main__":
    main()
