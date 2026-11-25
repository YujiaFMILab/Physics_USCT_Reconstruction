# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train raw-plus-translated hybrid-Drift Stage 2 from the clean 2D prior."""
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

from training.train_3d_stage2 import R_LIST, Stage2Dataset, make_blur, save_atomic
from utils.drift_loss import drift_loss
from utils.models import DriftUNet, sample_drift
from utils.paper_data import DEFAULT_MANIFEST, MASK, PAPER_ROOT, feature_path_3d, require_conda_environment, samples_3d, sha256_file
from utils.three_d import ATTENUATION_SCALE, SOS_CENTER, SOS_SCALE, normalized_channels
from utils.translation import CONFIG_PATH, MODEL_ROOT, augmented_round2_path, expand_prefix_state


def load_arrays(records):
    inputs = np.empty((len(records), 17, 256, 256), dtype=np.float16)
    targets = np.empty((len(records), 2, 256, 256), dtype=np.float16)
    for index, record in enumerate(records):
        path = augmented_round2_path(record)
        with np.load(path, allow_pickle=False) as cache:
            prediction = cache["stage1_prediction"].astype(np.float32)
            raw_channels = normalized_channels(cache["raw_physics"])
            translated_channels = normalized_channels(cache["translated_physics"])
            metadata = json.loads(str(cache["metadata_json"].item()))
            expected = "full_train_model"
            if metadata["prediction_kind"] != expected or metadata["test_split_accessed"]:
                raise PermissionError(path)
        with np.load(feature_path_3d("round1", record), allow_pickle=False) as raw:
            if raw["gt_sos"].dtype != np.float16 or raw["gt_atten"].dtype != np.float16:
                raise TypeError("Frozen training-GT cache contract changed")
            sos = raw["gt_sos"].astype(np.float32)
            attenuation = raw["gt_atten"].astype(np.float32)
        inputs[index] = np.concatenate([
            ((prediction - SOS_CENTER) / SOS_SCALE)[None], raw_channels, translated_channels]).astype(np.float16)
        targets[index] = np.stack([(sos - SOS_CENTER) / SOS_SCALE,
                                   attenuation / ATTENUATION_SCALE]).astype(np.float16)
    return inputs, targets


def initialize_model(cfg, model, probe):
    entry = cfg["stage2_hybrid_drift"]["initialization_artifact"]
    path = PAPER_ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("Stage-2 initialization hash mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source_state = checkpoint["model_state"]
    expanded, keys = expand_prefix_state(model, source_state)
    if keys != ["enc.0.c1.weight"]:
        raise RuntimeError(f"Unexpected expanded Stage-2 parameters: {keys}")
    model.load_state_dict(expanded)
    reference = DriftUNet(cin=11).cuda().eval()
    reference.load_state_dict(source_state)
    model.eval()
    generator = torch.Generator(device="cuda").manual_seed(20260911)
    latent = torch.randn(1, 2, 256, 256, generator=generator, device="cuda")
    with torch.inference_mode():
        baseline = reference(torch.cat([latent, probe[:, :9]], dim=1))
        augmented = model(torch.cat([latent, probe], dim=1))
    error = float((baseline - augmented).abs().max())
    del reference
    if error > 1e-6:
        raise RuntimeError(f"Zero-added Stage-2 equivalence failed: {error}")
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
    stage = cfg["stage2_hybrid_drift"]
    index_path = PAPER_ROOT / "features_3d" / "round2" / "raw_plus_translated" / "index.json"
    index = json.loads(index_path.read_text())
    if not index["generation_complete"] or index["available_count"] != 675:
        raise RuntimeError("Incomplete augmented Round-2 cache")
    if index["config_sha256"] != sha256_file(CONFIG_PATH) or index["test_split_accessed"]:
        raise PermissionError("Invalid augmented Round-2 provenance")
    train_records = samples_3d(("train",), args.manifest)
    validation_records = samples_3d(("validation",), args.manifest)
    records = train_records + validation_records
    inputs, targets = load_arrays(records)
    ntrain = len(train_records)
    if (ntrain, len(validation_records)) != (555, 120):
        raise RuntimeError("Augmented Stage-2 count mismatch")
    output = MODEL_ROOT / "stage2" / f"seed{args.seed}"
    best_path, last_path = output / "best.pt", output / "last.pt"
    epoch80_path, final_path = output / "epoch080.pt", output / "final.pt"
    output.mkdir(parents=True, exist_ok=True)
    if best_path.is_file() and not (args.resume or args.check_only):
        raise FileExistsError(best_path)
    log = (PAPER_ROOT / "logs" / f"train_3d_augmented_stage2_seed{args.seed}.jsonl").open("a")

    def report(message, **fields):
        print(message, fields, flush=True)
        log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "message": message, **fields}, sort_keys=True) + "\n")
        log.flush()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = DriftUNet(cin=19).cuda()
    probe = torch.from_numpy(inputs[:1].astype(np.float32)).cuda()
    init_path, equivalence_error, expanded_keys = initialize_model(cfg, model, probe)
    ema = DriftUNet(cin=19).cuda()
    ema.load_state_dict(model.state_dict())
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    if args.check_only:
        with torch.inference_mode():
            result = sample_drift(ema, probe[0], samples=1, seed=0)
        if result.shape != (1, 2, 256, 256):
            raise RuntimeError(result.shape)
        report("augmented Stage-2 check-only passed", equivalence_max_abs=equivalence_error,
               expanded_keys=expanded_keys, test_split_accessed=False)
        return
    epochs = int(stage["epochs"])
    scheduler_tmax = int(stage["scheduler"]["T_max_epochs"])
    if epochs != 200 or scheduler_tmax != 200:
        raise RuntimeError("Augmented Stage-2 budget/scheduler must remain 200/200")
    loader = DataLoader(Stage2Dataset(inputs, targets, np.arange(ntrain), True),
                        batch_size=int(stage["batch_size"]), shuffle=True,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(stage["learning_rate"]),
                                  weight_decay=float(stage["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=scheduler_tmax, eta_min=float(stage["scheduler"]["eta_min"]))
    mask_bool = torch.from_numpy(MASK > 0).cuda()
    blur = make_blur(float(stage["hybrid_blur_sigma_px"]))
    provenance = {"experiment": "final_3d_raw_plus_translated_stage2", "seed": args.seed,
                  "upstream_stage1_seed": 0, "round2_index_sha256": sha256_file(index_path),
                  "manifest_sha256": sha256_file(args.manifest),
                  "config_sha256": sha256_file(CONFIG_PATH),
                  "initialization": str(init_path.resolve()),
                  "initialization_sha256": sha256_file(init_path),
                  "condition_order": ["stage1_prediction", "raw_3d_round2_8", "translated_round2_8"],
                  "expanded_zero_parameters": expanded_keys,
                  "initial_equivalence_max_abs": equivalence_error,
                  "train_prediction_kind": "full_train_model",
                  "validation_prediction_kind": "full_train_model",
                  "drift_supervision_target": "raw GT SoS + raw GT attenuation",
                  "target_blurred_before_drift_loss": False, "radii": list(R_LIST),
                  "K": int(stage["training_samples"]),
                  "blurred_l1_sigma_px": float(stage["hybrid_blur_sigma_px"]),
                  "blurred_l1_weight": float(stage["hybrid_blurred_sos_l1_weight"]),
                  "feature_noise_sigma": float(stage["feature_noise_sigma"]),
                  "ema": float(stage["ema"]),
                  "scheduler": {"type": "CosineAnnealingLR", "T_max": scheduler_tmax, "eta_min": 0.0},
                  "checkpoint_selection": "complete validation mean-of-4 raw-SoS MAE",
                  "runtime_environment": "ut", "test_split_accessed": False}
    start_epoch = 0
    best = float("inf")
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(last_path)
        saved = torch.load(last_path, map_location="cuda", weights_only=False)
        if saved["provenance"]["config_sha256"] != sha256_file(CONFIG_PATH):
            raise ValueError("Cannot resume augmented Stage 2 after config change")
        model.load_state_dict(saved["model_state"])
        ema.load_state_dict(saved["ema_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch = int(saved["epoch"])
        best = float(saved["best_validation_mae_ms"])

    def embed(images):
        return images[:, :, mask_bool].reshape(images.shape[0], -1)

    @torch.inference_mode()
    def validation_metrics():
        ema.eval()
        sos_error = attenuation_error = 0.0
        pixels = 0
        for local, index in enumerate(range(ntrain, len(records))):
            condition = torch.from_numpy(inputs[index].astype(np.float32)).cuda()
            samples = sample_drift(ema, condition, samples=4,
                                   seed=args.seed * 100000 + local)
            estimate = samples.mean(0)
            target = torch.from_numpy(targets[index].astype(np.float32)).cuda()
            sos_error += float((estimate[0] - target[0]).abs()[mask_bool].sum())
            attenuation_error += float((estimate[1] - target[1]).abs()[mask_bool].sum())
            pixels += int(mask_bool.sum())
        return sos_error / pixels * SOS_SCALE, attenuation_error / pixels * ATTENUATION_SCALE

    report("initialized augmented hybrid-Drift Stage 2", seed=args.seed,
           train=ntrain, validation=len(validation_records), epochs=epochs,
           equivalence_max_abs=equivalence_error, test_split_accessed=False)
    K = int(stage["training_samples"])
    ema_decay = float(stage["ema"])
    weight = float(stage["hybrid_blurred_sos_l1_weight"])
    for epoch in range(start_epoch, epochs):
        started = time.time()
        model.train()
        total_values, drift_values, l1_values = [], [], []
        for condition, target, mask in loader:
            condition, target, mask = condition.cuda(non_blocking=True), target.cuda(non_blocking=True), mask.cuda(non_blocking=True)
            batch, _, height, width = condition.shape
            latent = torch.randn(batch, K, 2, height, width, device="cuda")
            repeated = condition[:, None].expand(-1, K, -1, -1, -1).reshape(batch * K, -1, height, width)
            output = model(torch.cat([latent.reshape(batch * K, 2, height, width), repeated], dim=1))
            base = torch.stack([condition[:, 0], torch.zeros_like(condition[:, 0])], dim=1)
            generated = base[:, None] + output.reshape(batch, K, 2, height, width)
            embedded_generated = embed(generated.reshape(batch * K, 2, height, width)).reshape(batch, K, -1)
            embedded_target = embed(target).reshape(batch, 1, -1)
            drift, _ = drift_loss(embedded_generated, embedded_target, R_LIST)
            mean_sos = generated[:, :, 0].mean(1, keepdim=True)
            blurred_l1 = ((blur(mean_sos) - blur(target[:, :1])).abs() * mask).sum() / mask.sum()
            loss = drift + weight * blurred_l1
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for ema_parameter, model_parameter in zip(ema.parameters(), model.parameters()):
                    ema_parameter.mul_(ema_decay).add_(model_parameter, alpha=1 - ema_decay)
                for ema_buffer, model_buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(model_buffer)
            total_values.append(float(loss.detach()))
            drift_values.append(float(drift.detach()))
            l1_values.append(float(blurred_l1.detach()) * SOS_SCALE)
        scheduler.step()
        fields = {"epoch": epoch + 1, "train_total": float(np.mean(total_values)),
                  "train_drift": float(np.mean(drift_values)),
                  "train_blurred_sos_l1_ms": float(np.mean(l1_values)),
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "elapsed_seconds": time.time() - started}
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            validation_sos, validation_attenuation = validation_metrics()
            fields.update({"validation_raw_sos_mae_ms": validation_sos,
                           "validation_raw_attenuation_mae": validation_attenuation})
            if validation_sos < best:
                best = validation_sos
                fields["best_saved"] = True
                save_atomic({"model_state": ema.state_dict(), "epoch": epoch + 1,
                             "validation_raw_sos_mae_ms": validation_sos,
                             "validation_raw_attenuation_mae": validation_attenuation,
                             "provenance": provenance}, best_path)
            save_atomic({"model_state": model.state_dict(), "ema_state": ema.state_dict(),
                         "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                         "epoch": epoch + 1, "best_validation_mae_ms": best,
                         "provenance": provenance}, last_path)
            if epoch + 1 == 80:
                save_atomic({"model_state": ema.state_dict(), "epoch": 80,
                             "validation_raw_sos_mae_ms": validation_sos,
                             "validation_raw_attenuation_mae": validation_attenuation,
                             "provenance": provenance}, epoch80_path)
        fields["best_validation_mae_ms"] = best
        report(f"epoch {epoch + 1:03d}/{epochs}", **fields)
    save_atomic({"model_state": ema.state_dict(), "epoch": epochs,
                 "best_validation_mae_ms": best, "provenance": provenance}, final_path)
    report("augmented Stage-2 training complete", seed=args.seed,
           best_checkpoint=str(best_path), best_validation_mae_ms=best,
           test_split_accessed=False)


if __name__ == "__main__":
    main()
