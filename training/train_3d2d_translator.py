# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train the paper center-plane time-domain 3D-to-2D RF translator."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import json
import os
import queue
import random
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

from utils.paper_data import DEFAULT_MANIFEST, PAPER_ROOT, require_conda_environment, sha256_file
from utils.translation import (
    CONFIG_PATH, TRANSLATOR_CACHE, TRANSLATOR_MODEL_ROOT, TranslatorUNet,
    build_dtft, translator_cache_path, translator_records,
)

LOG_PATH = PAPER_ROOT / "logs" / "train_3d2d_translator.jsonl"
BEST_PATH = TRANSLATOR_MODEL_ROOT / "seed0" / "best.pt"
LAST_PATH = TRANSLATOR_MODEL_ROOT / "seed0" / "last.pt"


def prefetch(iterator, depth: int = 4):
    work_queue = queue.Queue(maxsize=depth)
    sentinel = object()

    def worker():
        try:
            for item in iterator:
                work_queue.put(item)
        except Exception as exc:
            work_queue.put(exc)
        finally:
            work_queue.put(sentinel)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = work_queue.get()
        if item is sentinel:
            return
        if isinstance(item, Exception):
            raise item
        yield item


class CacheIterator:
    def __init__(self, records, batch_size=8, chunk=2, shuffle=True, seed=0):
        self.records = records
        self.batch_size = batch_size
        self.chunk = chunk
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        order = np.arange(len(self.records))
        if self.shuffle:
            rng.shuffle(order)
        for start in range(0, len(order), self.chunk):
            x_values, y_values, tx_values = [], [], []
            for index in order[start:start + self.chunk]:
                path = translator_cache_path(self.records[int(index)])
                with np.load(path, allow_pickle=False) as cache:
                    x_values.append(cache["x3"].copy())
                    y_values.append(cache["x2"].copy())
                    tx_values.append(cache["tx"].astype(np.int64))
            x = np.concatenate(x_values)
            y = np.concatenate(y_values)
            tx = np.concatenate(tx_values)
            sample_order = np.arange(len(x))
            if self.shuffle:
                rng.shuffle(sample_order)
            for batch_start in range(0, len(sample_order), self.batch_size):
                selected = sample_order[batch_start:batch_start + self.batch_size]
                if self.shuffle and len(selected) < self.batch_size:
                    continue
                yield (torch.from_numpy(x[selected, None]),
                       torch.from_numpy(y[selected, None]),
                       torch.from_numpy(tx[selected]))


def save_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".pt", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(CONFIG_PATH.read_text())
    stage = cfg["translator"]
    if int(stage["seed"]) != 0:
        raise RuntimeError("The primary translator seed must remain predeclared as zero")
    index_path = TRANSLATOR_CACHE / "index.json"
    index = json.loads(index_path.read_text())
    if not index["generation_complete"] or index["available_count"] != 675:
        raise RuntimeError(f"Incomplete translator cache: {index_path}")
    if index["manifest_sha256"] != sha256_file(args.manifest):
        raise ValueError("Translator cache/manifest mismatch")
    if index["config_sha256"] != sha256_file(CONFIG_PATH) or index["test_split_accessed"]:
        raise PermissionError("Invalid translator cache provenance")
    train_records = translator_records(("train",), args.manifest)
    validation_records = translator_records(("validation",), args.manifest)
    if (len(train_records), len(validation_records)) != (555, 120):
        raise RuntimeError("Translator count mismatch")
    if BEST_PATH.is_file() and not (args.resume or args.check_only):
        raise FileExistsError(BEST_PATH)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a")

    def report(message: str, **fields) -> None:
        payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": message, **fields}
        print(message, fields, flush=True)
        log.write(json.dumps(payload, sort_keys=True) + "\n")
        log.flush()

    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = TranslatorUNet().cuda()
    parameter_count = sum(p.numel() for p in model.parameters())
    window, kernel_real, kernel_imag, time_vector = build_dtft(train_records[0])

    def dtft(waveform, transmitters):
        weighted = waveform[:, 0] * window[transmitters]
        return weighted @ kernel_real.T, weighted @ kernel_imag.T

    def objective(prediction, target, transmitters):
        pred_real, pred_imag = dtft(prediction, transmitters)
        true_real, true_imag = dtft(target, transmitters)
        numerator = ((pred_real - true_real).square() + (pred_imag - true_imag).square()).sum()
        denominator = (true_real.square() + true_imag.square()).sum().clamp_min(1e-30)
        return numerator / denominator

    if args.check_only:
        cache_path = translator_cache_path(train_records[0])
        with np.load(cache_path, allow_pickle=False) as cache:
            x = torch.from_numpy(cache["x3"][:1, None]).cuda()
            y = torch.from_numpy(cache["x2"][:1, None]).cuda()
            tx = torch.from_numpy(cache["tx"][:1].astype(np.int64)).cuda()
        with torch.inference_mode():
            prediction = model(x)
            loss = objective(prediction, y, tx)
        if prediction.shape != y.shape or not torch.isfinite(loss):
            raise RuntimeError("Translator check-only forward failed")
        report("translator check-only passed", parameter_count=parameter_count,
               input_shape=list(x.shape), loss=float(loss), rf_dtype=str(x.dtype),
               crop_microseconds=[float(time_vector[0] * 1e6), float(time_vector[-1] * 1e6)],
               test_split_accessed=False)
        return

    epochs = int(stage["epochs"])
    steps_per_epoch = int(stage["steps_per_epoch"])
    batch_size = int(stage["batch_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(stage["learning_rate"]),
                                  weight_decay=float(stage["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(stage["scheduler"]["T_max_epochs"]),
        eta_min=float(stage["scheduler"]["eta_min"]))
    if scheduler.T_max != epochs:
        raise RuntimeError("Translator scheduler T_max must equal epoch budget")
    provenance = {
        "experiment": "final_3d2d_translator",
        "seed": seed,
        "architecture": "center-plane time-domain GroupNorm U-Net",
        "parameter_count": parameter_count,
        "manifest_sha256": sha256_file(args.manifest),
        "config_sha256": sha256_file(CONFIG_PATH),
        "cache_index_sha256": sha256_file(index_path),
        "train_sample_ids": [r["sample_id"] for r in train_records],
        "validation_sample_ids": [r["sample_id"] for r in validation_records],
        "rf_source_minimum_dtype": "float32",
        "rf_working_dtype": "float32",
        "rf_cache_dtype": "float32",
        "loss": "pure relative complex DTFT squared error",
        "frequencies_mhz": [0.9, 1.1],
        "crop_source_indices": [1264, 2160],
        "time_decimation": 2,
        "steps_per_epoch": steps_per_epoch,
        "scheduler": {"type": "CosineAnnealingLR", "T_max": epochs, "eta_min": 0.0},
        "runtime_environment": "ut",
        "test_split_accessed": False,
    }
    start_epoch = 0
    best = float("inf")
    if args.resume:
        if not LAST_PATH.is_file():
            raise FileNotFoundError(LAST_PATH)
        saved = torch.load(LAST_PATH, map_location="cuda", weights_only=False)
        if saved["provenance"]["config_sha256"] != sha256_file(CONFIG_PATH):
            raise ValueError("Cannot resume translator after config change")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch = int(saved["epoch"])
        best = float(saved["best_validation_band_error"])

    @torch.inference_mode()
    def evaluate():
        model.eval()
        band_numerator = band_denominator = 0.0
        time_numerator = time_denominator = 0.0
        inner = np.zeros(2, dtype=np.float64)
        pred_power = np.zeros(2, dtype=np.float64)
        true_power = np.zeros(2, dtype=np.float64)
        batches = 0
        iterator = CacheIterator(validation_records, batch_size=batch_size,
                                 chunk=int(stage["cache_chunk_acquisitions"]),
                                 shuffle=False, seed=seed)
        for x, y, tx in prefetch(iter(iterator)):
            x, y, tx = x.cuda(non_blocking=True), y.cuda(non_blocking=True), tx.cuda(non_blocking=True)
            prediction = model(x)
            pr, pi = dtft(prediction, tx)
            yr, yi = dtft(y, tx)
            band_numerator += float(((pr - yr).square() + (pi - yi).square()).sum())
            band_denominator += float((yr.square() + yi.square()).sum())
            time_numerator += float((prediction - y).square().sum())
            time_denominator += float(y.square().sum())
            for frequency in range(2):
                inner[frequency] += float((pr[..., frequency] * yr[..., frequency] +
                                           pi[..., frequency] * yi[..., frequency]).sum())
                pred_power[frequency] += float((pr[..., frequency].square() +
                                                pi[..., frequency].square()).sum())
                true_power[frequency] += float((yr[..., frequency].square() +
                                                yi[..., frequency].square()).sum())
            batches += 1
        rho = inner / np.sqrt(np.maximum(pred_power * true_power, 1e-30))
        return {"band_relative_squared_error": band_numerator / band_denominator,
                "time_relative_squared_error": time_numerator / time_denominator,
                "rho_0p9mhz": float(rho[0]), "rho_1p1mhz": float(rho[1]),
                "validation_batches": batches}

    report("initialized translator training", train_acquisitions=len(train_records),
           validation_acquisitions=len(validation_records), epochs=epochs,
           steps_per_epoch=steps_per_epoch, parameter_count=parameter_count,
           start_epoch=start_epoch, test_split_accessed=False)
    for epoch in range(start_epoch, epochs):
        started = time.time()
        model.train()
        losses = []
        iterator = CacheIterator(train_records, batch_size=batch_size,
                                 chunk=int(stage["cache_chunk_acquisitions"]),
                                 shuffle=True, seed=seed + epoch)
        for step, (x, y, tx) in enumerate(prefetch(iter(iterator))):
            if step >= steps_per_epoch:
                break
            x, y, tx = x.cuda(non_blocking=True), y.cuda(non_blocking=True), tx.cuda(non_blocking=True)
            loss = objective(model(x), y, tx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if len(losses) != steps_per_epoch:
            raise RuntimeError(f"Epoch produced {len(losses)} of {steps_per_epoch} steps")
        scheduler.step()
        fields = {"epoch": epoch + 1, "train_band_error": float(np.mean(losses)),
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "elapsed_seconds": time.time() - started}
        validate_now = ((epoch + 1) % int(stage["validation_every_epochs"]) == 0 or
                        epoch + 1 == epochs)
        if validate_now:
            metrics = evaluate()
            fields.update({"validation_" + key: value for key, value in metrics.items()})
            score = metrics["band_relative_squared_error"]
            if score < best:
                best = score
                fields["best_saved"] = True
                save_atomic({"model_state": model.state_dict(), "epoch": epoch + 1,
                             "validation_metrics": metrics, "provenance": provenance}, BEST_PATH)
            save_atomic({"model_state": model.state_dict(),
                         "optimizer_state": optimizer.state_dict(),
                         "scheduler_state": scheduler.state_dict(), "epoch": epoch + 1,
                         "best_validation_band_error": best,
                         "provenance": provenance}, LAST_PATH)
        fields["best_validation_band_error"] = best
        report(f"translator epoch {epoch + 1:03d}/{epochs}", **fields)
    report("translator training complete", best_checkpoint=str(BEST_PATH),
           best_validation_band_error=best, test_split_accessed=False)


if __name__ == "__main__":
    main()
