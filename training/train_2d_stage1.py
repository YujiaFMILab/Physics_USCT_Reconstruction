# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train the leakage-free final 2D Stage-1 model from scratch.

Only round-one caches belonging to train and validation are accepted. The
complete 120-acquisition validation set selects the best checkpoint; test data
has no code path in this runner.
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
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, median_filter
from torch.utils.data import DataLoader, Dataset

from utils.models import UNet, WIDTHS
from utils.paper_data import (
    DEFAULT_MANIFEST,
    MASK,
    PAPER_ROOT,
    feature_path,
    gdl,
    physics_channel_indices,
    samples_2d,
    sha256_file,
    require_conda_environment,
)


CONFIG_PATH = PAPER_ROOT / "configs" / "final_2d.json"
MODEL_ROOT = PAPER_ROOT / "model_weights" / "2d"
LOG_ROOT = PAPER_ROOT / "logs"
SOS_CENTER = 1500.0
SOS_SCALE = 50.0


class Stage1Dataset(Dataset):
    def __init__(self, inputs: np.ndarray, targets: np.ndarray,
                 indices: np.ndarray, augment: bool,
                 gradient_targets: np.ndarray | None = None):
        self.inputs = inputs
        self.targets = targets
        self.indices = indices
        self.augment = augment
        self.gradient_targets = gradient_targets
        self.mask = torch.from_numpy(MASK)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        inputs = torch.from_numpy(self.inputs[index].astype(np.float32))
        target = torch.from_numpy(self.targets[index].astype(np.float32))[None]
        gradient_target = (torch.from_numpy(
            self.gradient_targets[index].astype(np.float32))[None]
            if self.gradient_targets is not None else None)
        mask = self.mask[None].clone()
        if self.augment:
            rotation = int(torch.randint(0, 4, ()).item())
            if rotation:
                inputs = torch.rot90(inputs, rotation, (1, 2))
                target = torch.rot90(target, rotation, (1, 2))
                if gradient_target is not None:
                    gradient_target = torch.rot90(gradient_target, rotation, (1, 2))
                mask = torch.rot90(mask, rotation, (1, 2))
            if bool(torch.rand(()) < 0.5):
                inputs = torch.flip(inputs, (2,))
                target = torch.flip(target, (2,))
                if gradient_target is not None:
                    gradient_target = torch.flip(gradient_target, (2,))
                mask = torch.flip(mask, (2,))
        return ((inputs, target, mask, gradient_target)
                if gradient_target is not None else (inputs, target, mask))


def load_arrays(manifest_path: Path, logger, target_blur_sigma: float = 0.8,
                include_raw_targets: bool = False,
                median_target_size: int | None = None) -> tuple:
    if median_target_size is not None:
        if not include_raw_targets or median_target_size < 3 or median_target_size % 2 != 1:
            raise ValueError("Median GDL target requires an odd size >=3 and an extra target array")
    train_records = samples_2d(("train",), manifest_path)
    validation_records = samples_2d(("validation",), manifest_path)
    records = train_records + validation_records
    selected = physics_channel_indices(nfreq=2, banks=(0, 1), components=(0, 1))
    if selected != [0, 1, 3, 4, 6, 7, 9, 10]:
        raise RuntimeError(f"Unexpected canonical channel selection: {selected}")
    inputs = np.empty((len(records), 9, 256, 256), dtype=np.float16)
    targets = np.empty((len(records), 256, 256), dtype=np.float16)
    validation_raw = np.empty((len(validation_records), 256, 256), dtype=np.float16)
    raw_targets = (np.empty((len(records), 256, 256), dtype=np.float16)
                   if include_raw_targets else None)
    for index, record in enumerate(records):
        path = feature_path("round1", record)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Complete generate_2d_round1.py first.")
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["sample_id"].item()) != record["sample_id"]:
                raise ValueError(f"Sample mismatch in {path}")
            if str(cache["split"].item()) != record["split"]:
                raise ValueError(f"Split mismatch in {path}")
            tof = (cache["tof"].astype(np.float32) - SOS_CENTER) / SOS_SCALE
            channels = cache["physics"].astype(np.float32)[selected]
            channel_std = channels.reshape(len(selected), -1).std(axis=1)
            if np.any(channel_std <= 1e-12) or not np.isfinite(channel_std).all():
                raise FloatingPointError(f"Degenerate physics channel in {path}")
            channels /= channel_std[:, None, None]
            raw_sos = cache["gt_sos"].astype(np.float32)
        inputs[index] = np.concatenate([tof[None], channels]).astype(np.float16)
        target_sos = (raw_sos if target_blur_sigma == 0
                      else gaussian_filter(raw_sos, target_blur_sigma))
        targets[index] = ((target_sos - SOS_CENTER) /
                          SOS_SCALE).astype(np.float16)
        if raw_targets is not None:
            gradient_sos = (median_filter(raw_sos, size=median_target_size,
                                          mode="reflect")
                            if median_target_size is not None else raw_sos)
            raw_targets[index] = ((gradient_sos - SOS_CENTER) /
                                  SOS_SCALE).astype(np.float16)
        if record["split"] == "validation":
            validation_raw[index - len(train_records)] = (
                (raw_sos - SOS_CENTER) / SOS_SCALE).astype(np.float16)
        if (index + 1) % 100 == 0 or index + 1 == len(records):
            logger(f"loaded {index + 1}/{len(records)} caches")
    output = (records, inputs, targets, validation_raw, len(train_records), selected)
    return (*output, raw_targets) if include_raw_targets else output


def save_torch_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=".pt", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=0, choices=(0,))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.target_blur_sigma=0.8
    args.selection_metric="raw"
    args.gdl_target="training"
    args.run_name="target_blur0p8"

    config = json.loads(CONFIG_PATH.read_text())
    epochs = args.epochs or int(config["stage1"]["epochs"])
    batch_size = int(config["stage1"]["batch_size"])
    learning_rate = float(config["stage1"]["learning_rate"])
    weight_decay = float(config["stage1"]["weight_decay"])
    target_blur_sigma = (float(config["data"]["ground_truth_blur_sigma_px"])
                         if args.target_blur_sigma is None
                         else float(args.target_blur_sigma))
    if target_blur_sigma < 0:
        raise ValueError("--target-blur-sigma must be non-negative")
    if args.run_name:
        run_dir = MODEL_ROOT / "main" / args.run_name / f"seed{args.seed}"
        log_path = LOG_ROOT / f"train_2d_{args.run_name}_seed{args.seed}.jsonl"
    else:
        run_dir = MODEL_ROOT / f"stage1_seed{args.seed}"
        log_path = LOG_ROOT / f"train_2d_stage1_seed{args.seed}.jsonl"
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if best_path.exists() and not (args.resume or args.overwrite or args.check_only):
        raise FileExistsError(
            f"{best_path} already exists; use --resume or explicitly --overwrite")

    log_handle = log_path.open("a")
    def report(message: str, **fields) -> None:
        print(message, flush=True)
        payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "message": message, **fields}
        log_handle.write(json.dumps(payload, sort_keys=True) + "\n")
        log_handle.flush()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    loaded = load_arrays(
        args.manifest, report, target_blur_sigma=target_blur_sigma,
        include_raw_targets=args.gdl_target in ("raw", "median3"),
        median_target_size=3 if args.gdl_target == "median3" else None)
    records, inputs, targets, validation_raw, ntrain, selected = loaded[:6]
    gradient_targets = loaded[6] if args.gdl_target in ("raw", "median3") else None
    nvalidation = len(records) - ntrain
    expected = config["data"]["expected_acquisitions"]
    if (ntrain, nvalidation) != (expected["train"], expected["validation"]):
        raise RuntimeError(
            f"Data count mismatch: {(ntrain, nvalidation)} != "
            f"{(expected['train'], expected['validation'])}")

    model = UNet(cin=inputs.shape[1], widths=tuple(config["stage1"]["widths"])).cuda()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    report("initialized final 2D Stage 1 from scratch",
           seed=args.seed, train=ntrain, validation=nvalidation,
           parameters=parameter_count, selected_channels=selected,
           target_blur_sigma_px=target_blur_sigma,
           gdl_target=args.gdl_target,
           selection_metric=args.selection_metric,
           run_name=args.run_name or "canonical",
           test_split_accessed=False)
    if args.check_only:
        with torch.no_grad():
            output = model(torch.from_numpy(inputs[:1].astype(np.float32)).cuda())
        if output.shape != (1, 1, 256, 256):
            raise RuntimeError(output.shape)
        report("check-only validation passed", output_shape=list(output.shape))
        return

    train_indices = np.arange(ntrain)
    validation_indices = np.arange(ntrain, len(records))
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Stage1Dataset(inputs, targets, train_indices, True, gradient_targets),
        batch_size=batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
        generator=loader_generator)
    validation_loader = DataLoader(
        Stage1Dataset(inputs, targets, validation_indices, False),
        batch_size=batch_size, shuffle=False, num_workers=min(args.workers, 2),
        pin_memory=True, persistent_workers=args.workers > 0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    mask_bool = torch.from_numpy(MASK > 0).cuda()

    start_epoch = 0
    best_validation = float("inf")
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {last_path}")
        checkpoint = torch.load(last_path, map_location="cuda", weights_only=False)
        prior = checkpoint["provenance"]
        if (prior.get("run_name") != (args.run_name or "canonical") or
                prior.get("gdl_target", "training") != args.gdl_target or
                float(prior["target_blur_sigma_px"]) != target_blur_sigma or
                prior["selection_metric"] != args.selection_metric or
                prior["manifest_sha256"] != sha256_file(args.manifest) or
                prior["config_sha256"] != sha256_file(CONFIG_PATH)):
            raise ValueError(f"Resume configuration differs from {last_path}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"])
        best_validation = float(checkpoint["best_validation_mae_ms"])
        report("resumed training", start_epoch=start_epoch,
               best_validation_mae_ms=best_validation)

    provenance = {
        "experiment": "final_2d_stage1",
        "initialization": "scratch",
        "seed": args.seed,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "config": str(CONFIG_PATH.resolve()),
        "config_sha256": sha256_file(CONFIG_PATH),
        "train_sample_ids": [r["sample_id"] for r in records[:ntrain]],
        "validation_sample_ids": [r["sample_id"] for r in records[ntrain:]],
        "test_split_accessed": False,
        "physics_channel_indices": selected,
        "physics_channel_order": "bank-major/frequency-major/[Re,Im,magnitude]",
        "parameter_count": parameter_count,
        "target_blur_sigma_px": target_blur_sigma,
        "gdl_target": args.gdl_target,
        "gdl_filter": ({"name": "median", "size": 3, "mode": "reflect",
                        "input": "raw cached GT"}
                       if args.gdl_target == "median3" else None),
        "gdl_weight": (0.0 if args.gdl_target == "none"
                       else float(config["stage1"]["loss"]["gradient_difference"])),
        "selection_metric": args.selection_metric,
        "run_name": args.run_name or "canonical",
        "runtime_environment": "ut",
    }

    for epoch in range(start_epoch, epochs):
        epoch_started = time.time()
        model.train()
        training_l1 = []
        training_total = []
        for batch in train_loader:
            batch_inputs, batch_targets, batch_mask = batch[:3]
            batch_inputs = batch_inputs.cuda(non_blocking=True)
            batch_targets = batch_targets.cuda(non_blocking=True)
            batch_mask = batch_mask.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = batch_inputs[:, :1] + model(batch_inputs)
            l1 = ((prediction - batch_targets).abs() * batch_mask).sum() / batch_mask.sum()
            if args.gdl_target == "none":
                loss = l1
            else:
                gradient_target = (batch[3].cuda(non_blocking=True)
                                   if args.gdl_target in ("raw", "median3")
                                   else batch_targets)
                loss = l1 + provenance["gdl_weight"] * gdl(
                    prediction, gradient_target, batch_mask)
            loss.backward()
            optimizer.step()
            training_l1.append(float(l1.detach()))
            training_total.append(float(loss.detach()))
        scheduler.step()

        model.eval()
        validation_abs_blurred = 0.0
        validation_abs_raw = 0.0
        validation_pixels = 0
        raw_offset = 0
        with torch.no_grad():
            for batch_inputs, batch_targets, batch_mask in validation_loader:
                count = batch_inputs.shape[0]
                batch_inputs = batch_inputs.cuda(non_blocking=True)
                batch_targets = batch_targets.cuda(non_blocking=True)
                batch_mask = batch_mask.cuda(non_blocking=True)
                prediction = batch_inputs[:, :1] + model(batch_inputs)
                validation_abs_blurred += float(
                    ((prediction - batch_targets).abs() * batch_mask).sum())
                raw = torch.from_numpy(
                    validation_raw[raw_offset:raw_offset + count].astype(np.float32)
                )[:, None].cuda(non_blocking=True)
                validation_abs_raw += float(
                    ((prediction - raw).abs() * batch_mask).sum())
                validation_pixels += int(batch_mask.sum().item())
                raw_offset += count
        validation_target_mae = validation_abs_blurred / validation_pixels * SOS_SCALE
        validation_raw_mae = validation_abs_raw / validation_pixels * SOS_SCALE
        selection_value = (validation_raw_mae if args.selection_metric == "raw"
                           else validation_target_mae)
        is_best = selection_value < best_validation
        if is_best:
            best_validation = selection_value
            save_torch_atomic({
                "model_state": model.state_dict(),
                "epoch": epoch + 1,
                "validation_training_target_sos_mae_ms": validation_target_mae,
                "validation_raw_sos_mae_ms": validation_raw_mae,
                "provenance": provenance,
            }, best_path)
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == epochs:
            save_torch_atomic({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_validation_mae_ms": best_validation,
                "provenance": provenance,
            }, last_path)
        report(
            f"epoch {epoch + 1:03d}/{epochs}: target {validation_target_mae:.3f} m/s "
            f"raw {validation_raw_mae:.3f}, best-{args.selection_metric} "
            f"{best_validation:.3f}",
            epoch=epoch + 1,
            training_l1_ms=float(np.mean(training_l1) * SOS_SCALE),
            training_total_normalized=float(np.mean(training_total)),
            validation_training_target_sos_mae_ms=validation_target_mae,
            validation_raw_sos_mae_ms=validation_raw_mae,
            best_validation_mae_ms=best_validation,
            selection_metric=args.selection_metric,
            target_blur_sigma_px=target_blur_sigma,
            best_saved=is_best,
            learning_rate=optimizer.param_groups[0]["lr"],
            elapsed_seconds=time.time() - epoch_started,
        )
    report("training complete", best_checkpoint=str(best_path),
           best_validation_mae_ms=best_validation)


if __name__ == "__main__":
    main()
