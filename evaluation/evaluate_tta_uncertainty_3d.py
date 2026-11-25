#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Compare free D4 TTA spread with 32-draw latent uncertainty on validation.

The eight inverse-aligned predictions are exactly those used by paper D4
inference. GT-derived tissue masks are used only to evaluate the association.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from scipy.stats import spearmanr

from utils.inference import D4, d4_median
from evaluation.evaluate_latent_uncertainty_3d import CHECKPOINT, FOV, load_condition, pearson
from utils.models import DriftUNet
from utils.paper_data import DEFAULT_MANIFEST, PAPER_ROOT, require_conda_environment, samples_3d, sha256_file
from utils.three_d import resampled_ground_truth


ROOT = PAPER_ROOT / "results/tta_uncertainty_3d"
FIGURES = PAPER_ROOT / "figures/tta_uncertainty_3d"
LATENT = PAPER_ROOT / "results/latent_uncertainty_3d"
EXAMPLE_INDICES = (114, 69, 49)  # Same three cases as the paper latent figure.
MASKS = ("fov", "tissue", "tissue_interior")
MODALITIES = ("sos", "attenuation")
METRICS = ("spearman", "pearson", "mean_uncertainty", "mean_absolute_error",
           "top_error_decile_recall_at_top_uncertainty_decile")


def mask_metrics(median: np.ndarray, spread: np.ndarray, target: np.ndarray,
                 mask: np.ndarray) -> dict:
    u = spread[mask].astype(np.float64)
    e = np.abs(median[mask].astype(np.float64) - target[mask].astype(np.float64))
    if len(u) < 1000 or not np.isfinite(u).all() or not np.isfinite(e).all():
        raise ValueError("Invalid uncertainty or target within analysis mask")
    rho = float(spearmanr(u, e).statistic)
    result = {
        "pixel_count": int(len(u)),
        "mean_uncertainty": float(u.mean()),
        "mean_absolute_error": float(e.mean()),
        "spearman": rho,
        "pearson": pearson(u, e),
        "top_error_decile_recall_at_top_uncertainty_decile": float(
            np.mean(u[e >= np.quantile(e, 0.9)] >= np.quantile(u, 0.9))),
    }
    if any(not np.isfinite(value) for value in result.values()):
        raise FloatingPointError("Undefined uncertainty/error association")
    return result


def load_reference(records: list[dict]) -> dict:
    config = json.loads((LATENT / "config.json").read_text())
    if (config["split"] != "validation" or config["draws_per_case"] != 32
            or config["model_checkpoint_sha256"] != sha256_file(CHECKPOINT)
            or config["manifest_sha256"] != sha256_file(DEFAULT_MANIFEST)):
        raise ValueError("Latent reference has different split, model, or protocol")
    whole = [json.loads(line) for line in (LATENT / "per_case.jsonl").read_text().splitlines() if line]
    tissue = [json.loads(line) for line in (LATENT / "tissue_per_case.jsonl").read_text().splitlines() if line]
    expected = [record["sample_id"] for record in records]
    if len(expected) != 120 or [x["sample_id"] for x in whole] != expected or [x["sample_id"] for x in tissue] != expected:
        raise ValueError("Latent per-case result order differs from validation manifest")
    return {"config": config, "whole": whole, "tissue": tissue}


def paired_summary(rows: list[dict], reference: dict) -> dict:
    phantoms = sorted({row["phantom_id"] for row in rows})
    if len(rows) != 120 or len(phantoms) != 30:
        raise ValueError("Complete 120-case, 30-phantom validation needed for summary")
    rng = np.random.default_rng(20261029)
    bootstrap = rng.integers(0, len(phantoms), (5000, len(phantoms)))
    output = {"acquisition_count": len(rows), "phantom_count": len(phantoms),
              "bootstrap_unit": "phantom (four slices per phantom)",
              "modalities": {}}
    for modality in MODALITIES:
        output["modalities"][modality] = {}
        for mask in MASKS:
            result = {}
            for metric in METRICS:
                tta = np.array([row[modality][mask][metric] for row in rows])
                latent = np.array([
                    (reference["whole"][i][modality][metric] if mask == "fov"
                     else reference["tissue"][i][modality][mask][metric])
                    for i in range(len(rows))])
                by_phantom = np.array([[np.mean(values[[j for j, row in enumerate(rows)
                                                         if row["phantom_id"] == phantom]])
                                        for phantom in phantoms]
                                       for values in (tta, latent, tta - latent)])
                means = by_phantom.mean(axis=1)
                result[metric] = {
                    "tta_mean": float(means[0]), "latent_32_mean": float(means[1]),
                    "tta_minus_latent_mean": float(means[2]),
                    "tta_phantom_bootstrap_95ci": [float(x) for x in
                        np.quantile(by_phantom[0][bootstrap].mean(axis=1), [0.025, 0.975])],
                    "latent_32_phantom_bootstrap_95ci": [float(x) for x in
                        np.quantile(by_phantom[1][bootstrap].mean(axis=1), [0.025, 0.975])],
                    "tta_minus_latent_phantom_bootstrap_95ci": [float(x) for x in
                        np.quantile(by_phantom[2][bootstrap].mean(axis=1), [0.025, 0.975])],
                }
            output["modalities"][modality][mask] = result
    return output


def plot_examples(rows: list[dict], reference: dict) -> Path:
    fig, axes = plt.subplots(3, 5, figsize=(14.5, 8.5), layout="constrained")
    for col, label in enumerate(("Ground truth", "TTA reconstruction", "Absolute error",
                                 "TTA uncertainty", "32-draw uncertainty")):
        axes[0, col].set_title(label, fontsize=11)
    sd_values = []
    for index in EXAMPLE_INDICES:
        with np.load(ROOT / "example_maps" / f"{rows[index]['sample_id']}.npz") as item:
            sd_values.append(item["sos_uncertainty"][FOV])
        with np.load(LATENT / "random_example_maps" / f"{rows[index]['sample_id']}.npz") as item:
            sd_values.append(item["sos_uncertainty"][FOV])
    sd_max = float(np.quantile(np.concatenate(sd_values), 0.99))
    images = {}
    for row_idx, index in enumerate(EXAMPLE_INDICES):
        case = rows[index]
        with np.load(ROOT / "example_maps" / f"{case['sample_id']}.npz") as item:
            maps = [item[key] for key in ("sos_target", "sos_median",
                                          "sos_absolute_error", "sos_uncertainty")]
        with np.load(LATENT / "random_example_maps" / f"{case['sample_id']}.npz") as item:
            maps.append(item["sos_uncertainty"])
        for col, values in enumerate(maps):
            image = axes[row_idx, col].imshow(np.where(FOV, values, np.nan),
                origin="lower", extent=(-65, 65, -65, 65),
                cmap="turbo" if col < 2 else "magma",
                vmin=1400 if col < 2 else 0,
                vmax=1600 if col < 2 else (80 if col == 2 else sd_max))
            axes[row_idx, col].set(xlim=(-65, 65), ylim=(-50, 50))
            axes[row_idx, col].axis("off")
            images[col] = image
        tta_rho = case["sos"]["tissue"]["spearman"]
        latent_rho = reference["tissue"][index]["sos"]["tissue"]["spearman"]
        for col, rho in ((3, tta_rho), (4, latent_rho)):
            axes[row_idx, col].text(0, 41, f"tissue rho={rho:.3f}",
                                    ha="center", va="center", color="white", fontsize=8,
                                    bbox={"facecolor": "black", "alpha": 0.6,
                                          "edgecolor": "none", "pad": 2})
    fig.colorbar(images[1], ax=axes[:, :2], orientation="horizontal", fraction=0.045,
                 label="SoS (m/s)")
    fig.colorbar(images[2], ax=axes[:, 2], orientation="horizontal", fraction=0.045,
                 label="Absolute error (m/s)")
    fig.colorbar(images[4], ax=axes[:, 3:], orientation="horizontal", fraction=0.045,
                 label="Uncertainty SD (m/s); shared scale")
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "tta_vs_latent_sos_examples.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main() -> None:
    require_conda_environment("ut")
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.resume:
        raise ValueError("Choose --smoke or --resume")
    records = samples_3d(("validation",), DEFAULT_MANIFEST)
    reference = load_reference(records)
    config = {"split": "validation", "test_split_accessed": False,
              "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256_file(CHECKPOINT),
              "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
              "inference": "paper D4 eight inverse-aligned predictions, seed0, pixelwise median",
              "random_seed_policy": "validation_index * 8 + D4_index",
              "uncertainty": "pixelwise sample SD (ddof=1) of the same eight TTA predictions",
              "source_variation": "D4 transforms plus one Gaussian latent per view",
              "tissue_mask": "GT attenuation > 0.01 inside 62-mm FOV, analysis only",
              "tissue_interior_mask": "tissue mask eroded by 3 pixels, analysis only"}
    if args.smoke:
        rows = []
    elif args.resume:
        if json.loads((ROOT / "config.json").read_text()) != config:
            raise ValueError("Saved TTA protocol changed")
        rows = [json.loads(line) for line in (ROOT / "per_case.jsonl").read_text().splitlines() if line]
        if [row["sample_id"] for row in rows] != [record["sample_id"] for record in records[:len(rows)]]:
            raise ValueError("Saved TTA result order changed")
    else:
        if ROOT.exists():
            raise FileExistsError("TTA results already exist; use --resume")
        (ROOT / "example_maps").mkdir(parents=True)
        (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        rows = []
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint["provenance"].get("test_split_accessed", True):
        raise PermissionError("Unexpected paper checkpoint provenance")
    model = DriftUNet(cin=19).cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    started = time.time()
    for index in range(len(rows), 1 if args.smoke else len(records)):
        record = records[index]
        sos_gt, aa_gt = resampled_ground_truth(Path(record["gt_path"]))
        tissue = (aa_gt > 0.01) & FOV
        masks = {"fov": FOV, "tissue": tissue,
                 "tissue_interior": binary_erosion(tissue, iterations=3)}
        sos_median, aa_median, sos_samples, aa_samples = d4_median(
            model, load_condition(record), index * len(D4))
        row = {"sample_id": record["sample_id"], "phantom_id": record["phantom_id"],
               "z_offset_voxels": record["z_offset_voxels"]}
        for modality, median, samples, target in (
                ("sos", sos_median, sos_samples, sos_gt),
                ("attenuation", aa_median, aa_samples, aa_gt)):
            spread = samples.std(axis=0, ddof=1).astype(np.float32)
            row[modality] = {name: mask_metrics(median, spread, target, mask)
                             for name, mask in masks.items()}
            if not args.smoke and index in EXAMPLE_INDICES:
                row.setdefault("_maps", {})[modality] = {
                    "target": target, "median": median,
                    "absolute_error": np.abs(median - target).astype(np.float32),
                    "uncertainty": spread}
        if args.smoke:
            print(json.dumps({"smoke": "passed", "case": row,
                              "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3}),
                  flush=True)
            return
        if "_maps" in row:
            np.savez_compressed(ROOT / "example_maps" / f"{record['sample_id']}.npz",
                **{f"{modality}_{name}": values for modality, maps in row.pop("_maps").items()
                   for name, values in maps.items()})
        with (ROOT / "per_case.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        rows.append(row)
        if (index + 1) % 10 == 0:
            print(json.dumps({"done": index + 1, "total": len(records),
                              "elapsed_seconds": round(time.time() - started, 1),
                              "running_sos_tissue_rho": round(np.mean([
                                  r["sos"]["tissue"]["spearman"] for r in rows]), 4)}),
                  flush=True)
    summary = paired_summary(rows, reference)
    paper_metrics_path = PAPER_ROOT / "results/3d_translation/final_validation_metrics.json"
    paper_metrics = json.loads(paper_metrics_path.read_text())
    paper_mae = paper_metrics["augmented_stage2_per_seed_summary"]["0"]["sos_mae_ms"]
    tta_mae = summary["modalities"]["sos"]["fov"]["mean_absolute_error"]["tta_mean"]
    if not np.isclose(tta_mae, paper_mae, atol=1e-5, rtol=0):
        raise ValueError("TTA SoS MAE differs from the frozen paper D4 evaluator")
    summary["protocol"] = config
    summary["paper_d4_seed0_fov_sos_mae_verified"] = float(paper_mae)
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    figure = plot_examples(rows, reference)
    print(json.dumps({"summary": str(ROOT / "summary.json"), "figure": str(figure),
                      "sos_tissue": summary["modalities"]["sos"]["tissue"]["spearman"],
                      "sos_interior": summary["modalities"]["sos"]["tissue_interior"]["spearman"]}),
          flush=True)


if __name__ == "__main__":
    main()
