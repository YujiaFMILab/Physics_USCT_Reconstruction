#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Validation-only latent uncertainty audit of the paper-selected 3D Drift refiner.

The Stage-2 condition and seed-0 model stay fixed for each acquisition. Only
the two-channel Gaussian latent changes. This is deliberately separate from
D4 test-time augmentation and from variation across trained model seeds.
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
from scipy.stats import spearmanr

from utils.models import DriftUNet
from utils.paper_data import (
    DEFAULT_MANIFEST, GX_MM, GY_MM, MASK, PAPER_ROOT,
    require_conda_environment, samples_3d, sha256_file,
)
from utils.three_d import (
    ATTENUATION_SCALE, SOS_CENTER, SOS_SCALE,
    normalized_channels, resampled_ground_truth,
)
from utils.translation import MODEL_ROOT, augmented_round2_path


RESULT_ROOT = PAPER_ROOT / "results/latent_uncertainty_3d"
FIGURE_ROOT = PAPER_ROOT / "figures/latent_uncertainty_3d"
CHECKPOINT = PAPER_ROOT / "model_weights/translated_3d/stage2.pt"
DISPLAY_INDICES = (0, 39, 79, 119)  # Chosen by manifest position before seeing results.
FOV = MASK > 0
RADIUS = np.hypot(GX_MM, GY_MM)
MODALITIES = ("sos", "attenuation")


def load_condition(record: dict) -> np.ndarray:
    path = augmented_round2_path(record)
    with np.load(path, allow_pickle=False) as cache:
        if (str(cache["sample_id"].item()) != record["sample_id"]
                or str(cache["split"].item()) != "validation"):
            raise ValueError(f"Wrong validation cache identity: {path}")
        metadata = json.loads(str(cache["metadata_json"].item()))
        if (metadata.get("test_split_accessed", True)
                or metadata.get("prediction_kind") != "full_train_model"
                or metadata.get("crossfit_fold") is not None):
            raise PermissionError(f"Wrong validation feature provenance: {path}")
        prediction = cache["stage1_prediction"].astype(np.float32)
        raw = normalized_channels(cache["raw_physics"])
        translated = normalized_channels(cache["translated_physics"])
    condition = np.concatenate([
        ((prediction - SOS_CENTER) / SOS_SCALE)[None], raw, translated,
    ]).astype(np.float32)
    if condition.shape != (17, 256, 256) or not np.isfinite(condition).all():
        raise ValueError(f"Invalid Stage-2 condition: {path}")
    return condition


@torch.inference_mode()
def latent_draws(model: DriftUNet, condition: np.ndarray, draws: int,
                 batch_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Implement sample_drift in bounded batches, preserving its exact output rule."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    tensor = torch.from_numpy(condition).to(device)
    sos, attenuation = [], []
    for start in range(0, draws, batch_size):
        count = min(batch_size, draws - start)
        latent = torch.randn((count, 2, 256, 256), device=device,
                             generator=generator, dtype=torch.float32)
        output = model(torch.cat([latent, tensor[None].expand(count, -1, -1, -1)], 1))
        sos.append((tensor[0] + output[:, 0]).mul(SOS_SCALE).add(SOS_CENTER)
                   .cpu().numpy().astype(np.float32))
        attenuation.append(output[:, 1].mul(ATTENUATION_SCALE)
                           .cpu().numpy().astype(np.float32))
    return np.concatenate(sos), np.concatenate(attenuation)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64) - np.mean(x)
    b = np.asarray(y, dtype=np.float64) - np.mean(y)
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    if denominator <= 1e-18:
        raise FloatingPointError("Near-constant uncertainty or error map")
    return float(np.dot(a, b) / denominator)


def analyze_channel(samples: np.ndarray, target: np.ndarray) -> tuple[dict, dict]:
    median = np.median(samples, axis=0).astype(np.float32)
    uncertainty = samples.std(axis=0, ddof=1).astype(np.float32)
    absolute_error = np.abs(median - target).astype(np.float32)
    u = uncertainty[FOV].astype(np.float64)
    e = absolute_error[FOV].astype(np.float64)
    if not np.isfinite(u).all() or not np.isfinite(e).all():
        raise FloatingPointError("Non-finite uncertainty/error map")
    rank_correlation = float(spearmanr(u, e).statistic)
    if not np.isfinite(rank_correlation):
        raise FloatingPointError("Undefined uncertainty/error rank correlation")

    # Remove a coarse radial trend to test association beyond distance to FOV center.
    annulus = np.minimum((5 * (RADIUS[FOV] / 62.0) ** 2).astype(int), 4)
    u_residual, e_residual = u.copy(), e.copy()
    for band in range(5):
        selected = annulus == band
        u_residual[selected] -= u[selected].mean()
        e_residual[selected] -= e[selected].mean()

    edges = np.quantile(u, np.linspace(0.0, 1.0, 11))
    decile = np.searchsorted(edges[1:-1], u, side="right")
    error_cutoff = np.quantile(e, 0.9)
    high_error = e >= error_cutoff
    high_uncertainty = decile == 9
    deciles = [{
        "mean_uncertainty": float(u[decile == i].mean()),
        "mean_absolute_error": float(e[decile == i].mean()),
        "pixel_count": int(np.count_nonzero(decile == i)),
    } for i in range(10)]
    q05, q95 = np.quantile(samples, [0.05, 0.95], axis=0)
    first_std = samples[:len(samples)//2].std(axis=0, ddof=1)[FOV]
    second_std = samples[len(samples)//2:].std(axis=0, ddof=1)[FOV]
    metrics = {
        "mean_uncertainty": float(u.mean()),
        "mean_absolute_error": float(e.mean()),
        "pearson": pearson(u, e),
        "spearman": rank_correlation,
        "radial_adjusted_pearson": pearson(u_residual, e_residual),
        "split_half_uncertainty_spearman": float(spearmanr(first_std, second_std).statistic),
        "top_error_decile_recall_at_top_uncertainty_decile": float(
            np.count_nonzero(high_error & high_uncertainty) / np.count_nonzero(high_error)),
        "target_coverage_90pct_sample_interval": float(
            np.mean((target[FOV] >= q05[FOV]) & (target[FOV] <= q95[FOV]))),
        "target_coverage_median_plusminus_1std": float(np.mean(e <= u)),
        "target_coverage_median_plusminus_2std": float(np.mean(e <= 2*u)),
        "uncertainty_deciles": deciles,
    }
    if any(not np.isfinite(value) for key, value in metrics.items()
           if key != "uncertainty_deciles"):
        raise FloatingPointError("Non-finite uncertainty summary")
    return metrics, {"target": target, "median": median,
                     "absolute_error": absolute_error, "uncertainty": uncertainty}


def summarize(rows: list[dict], draws: int) -> dict:
    phantoms = sorted({row["phantom_id"] for row in rows})
    if len(rows) != 120 or len(phantoms) != 30:
        raise RuntimeError("Complete uncertainty summary requires 120 cases and 30 phantoms")
    rng = np.random.default_rng(20261029)
    bootstrap_indices = rng.integers(0, len(phantoms), (5000, len(phantoms)))
    output = {"split": "validation", "test_split_accessed": False,
              "acquisition_count": len(rows), "phantom_count": len(phantoms),
              "latent_draws_per_acquisition": draws, "model_seed": 0,
              "uncertainty_definition": "sample SD across independent latent draws, fixed Stage-2 condition and weights",
              "point_estimate": "pixelwise median of the same latent draws",
              "correlation_unit": "pixels within a 62-mm circular FOV, computed separately per acquisition",
              "bootstrap_unit": "phantom (four slices each)",
              "modalities": {}}
    names = ("mean_uncertainty", "mean_absolute_error", "pearson", "spearman",
             "radial_adjusted_pearson", "split_half_uncertainty_spearman",
             "top_error_decile_recall_at_top_uncertainty_decile",
             "target_coverage_90pct_sample_interval",
             "target_coverage_median_plusminus_1std",
             "target_coverage_median_plusminus_2std")
    for modality in MODALITIES:
        phantom_values = {
            name: np.array([np.mean([row[modality][name] for row in rows
                                     if row["phantom_id"] == phantom])
                            for phantom in phantoms], dtype=np.float64)
            for name in names
        }
        summary = {}
        for name, values in phantom_values.items():
            bootstrap = values[bootstrap_indices].mean(axis=1)
            summary[name] = {
                "mean": float(values.mean()),
                "phantom_bootstrap_95ci": [float(x) for x in np.quantile(
                    bootstrap, [0.025, 0.975])],
            }
        decile_output = []
        for index in range(10):
            point = {}
            for key in ("mean_uncertainty", "mean_absolute_error"):
                values = np.array([np.mean([
                    row[modality]["uncertainty_deciles"][index][key]
                    for row in rows if row["phantom_id"] == phantom])
                    for phantom in phantoms], dtype=np.float64)
                bootstrap = values[bootstrap_indices].mean(axis=1)
                point[key] = float(values.mean())
                point[key + "_phantom_bootstrap_95ci"] = [
                    float(x) for x in np.quantile(bootstrap, [0.025, 0.975])]
            decile_output.append(point)
        summary["uncertainty_deciles"] = decile_output
        summary["top_to_bottom_decile_error_ratio"] = (
            decile_output[-1]["mean_absolute_error"] /
            decile_output[0]["mean_absolute_error"])
        output["modalities"][modality] = summary
    return output


def plot_examples(records: list[dict], modality: str, draws: int) -> Path:
    sample_ids = [records[index]["sample_id"] for index in DISPLAY_INDICES]
    maps = [np.load(RESULT_ROOT / "example_maps" / f"{name}.npz")
            for name in sample_ids]
    errors = np.concatenate([item[modality + "_absolute_error"][FOV] for item in maps])
    uncertainties = np.concatenate([item[modality + "_uncertainty"][FOV] for item in maps])
    error_max = float(np.quantile(errors, 0.99))
    uncertainty_max = float(np.quantile(uncertainties, 0.99))
    if modality == "sos":
        main_limits, main_cmap, unit = (1400, 1600), "turbo", "m/s"
    else:
        main_limits, main_cmap, unit = (0, 0.21), "inferno", "attenuation units"
    fig, axes = plt.subplots(4, 4, figsize=(13, 11), layout="constrained")
    titles = ("Ground truth", "Latent median", "Absolute error", "Latent SD")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)
    image_main = image_error = image_uncertainty = None
    for row, (sample_id, item) in enumerate(zip(sample_ids, maps)):
        keys = ("target", "median", "absolute_error", "uncertainty")
        for column, key in enumerate(keys):
            value = np.where(FOV, item[modality + "_" + key], np.nan)
            if column < 2:
                cmap, limits = main_cmap, main_limits
            elif column == 2:
                cmap, limits = "magma", (0, error_max)
            else:
                cmap, limits = "magma", (0, uncertainty_max)
            image = axes[row, column].imshow(value, origin="lower",
                        extent=(-65, 65, -65, 65), cmap=cmap,
                        vmin=limits[0], vmax=limits[1])
            if column < 2:
                image_main = image
            elif column == 2:
                image_error = image
            else:
                image_uncertainty = image
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        record = records[DISPLAY_INDICES[row]]
        axes[row, 0].set_ylabel(
            f"{record['phantom_id']}\nz={record['z_offset_voxels']:+d} vox",
            fontsize=8)
    fig.colorbar(image_main, ax=axes[:, :2], label=unit, shrink=0.75)
    fig.colorbar(image_error, ax=axes[:, 2], label="Absolute error (" + unit + ")",
                 shrink=0.75)
    fig.colorbar(image_uncertainty, ax=axes[:, 3], label="Latent SD (" + unit + ")",
                 shrink=0.75)
    fig.suptitle(f"{modality.upper()}: fixed input/model, {draws} independent latent draws",
                 fontsize=14)
    path = FIGURE_ROOT / f"{modality}_uncertainty_examples.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    for item in maps:
        item.close()
    return path


def plot_summary(rows: list[dict], summary: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for column, modality in enumerate(MODALITIES):
        points = summary["modalities"][modality]["uncertainty_deciles"]
        x = np.array([point["mean_uncertainty"] for point in points])
        y = np.array([point["mean_absolute_error"] for point in points])
        low = np.array([point["mean_absolute_error_phantom_bootstrap_95ci"][0]
                        for point in points])
        high = np.array([point["mean_absolute_error_phantom_bootstrap_95ci"][1]
                         for point in points])
        axes[0, column].errorbar(x, y, yerr=(y-low, high-y), fmt="o-", capsize=2)
        for index, (xx, yy) in enumerate(zip(x, y), 1):
            axes[0, column].annotate(str(index), (xx, yy), xytext=(2, 3),
                                     textcoords="offset points", fontsize=7)
        axes[0, column].set(xlabel="Mean latent SD (m/s)" if modality == "sos"
                             else "Mean latent SD (attenuation units)",
                            ylabel="Mean absolute error (m/s)" if modality == "sos"
                             else "Mean absolute error (attenuation units)",
                            title=f"{modality.upper()}: uncertainty deciles")
        axes[0, column].grid(alpha=0.2)
    for modality, color in (("sos", "tab:blue"), ("attenuation", "tab:orange")):
        values = [row[modality]["spearman"] for row in rows]
        axes[1, 0].hist(values, bins=np.linspace(-1, 1, 31), alpha=0.6,
                        label=modality, color=color)
    axes[1, 0].axvline(0, color="black", linewidth=1)
    axes[1, 0].set(xlabel="Within-case Spearman rho: latent SD vs absolute error",
                   ylabel="Validation acquisitions", title="120 cases / 30 phantoms")
    axes[1, 0].legend()
    axes[1, 1].axhline(0.1, color="black", linestyle="--", label="chance (10%)")
    for index, (modality, color) in enumerate((("sos", "tab:blue"),
                                                ("attenuation", "tab:orange"))):
        values = [row[modality]["top_error_decile_recall_at_top_uncertainty_decile"]
                  for row in rows]
        axes[1, 1].boxplot(values, positions=[index], widths=0.45,
                           patch_artist=True,
                           boxprops={"facecolor": color, "alpha": 0.5})
    axes[1, 1].set(xticks=[0, 1], xticklabels=["SoS", "Attenuation"],
                   ylabel="Recall of top-error pixels in top-uncertainty decile",
                   title="Localized high-error detection")
    axes[1, 1].legend()
    fig.suptitle("Latent-only uncertainty versus reconstruction error (validation)",
                 fontsize=14)
    path = FIGURE_ROOT / "uncertainty_error_association.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main() -> None:
    require_conda_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.draws < 16 or args.draws % 2 or args.batch_size < 1:
        raise ValueError("Use at least 16 even-numbered draws and a positive batch size")
    if args.resume and args.smoke:
        raise ValueError("--resume and --smoke are mutually exclusive")
    records = samples_3d(("validation",), DEFAULT_MANIFEST)
    if len(records) != 120 or len({record["phantom_id"] for record in records}) != 30:
        raise RuntimeError("Unexpected paper validation split")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if (provenance.get("test_split_accessed", True)
            or provenance.get("target_blurred_before_drift_loss", True)
            or provenance.get("experiment") != "final_3d_raw_plus_translated_stage2"):
        raise PermissionError("Stage-2 checkpoint has wrong paper provenance")
    config = {"schema_version": 1, "split": "validation", "test_split_accessed": False,
              "model_checkpoint": str(CHECKPOINT.resolve()),
              "model_checkpoint_sha256": sha256_file(CHECKPOINT),
              "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
              "draws_per_case": args.draws, "batch_size": args.batch_size,
              "random_seed_policy": "20261029 + validation_index * 1000",
              "condition": "cached raw-plus-translated 3D Stage-2 input; fixed per acquisition",
              "variation_source": "independent Gaussian latent only; no D4 or model-seed mixing",
              "point_estimate": "pixelwise median of latent draws",
              "uncertainty": "sample standard deviation (ddof=1) of latent draws",
              "error": "absolute difference of latent median and original MAT ground truth",
              "mask": "62-mm radius circular FOV", "display_indices": list(DISPLAY_INDICES)}
    if not args.smoke:
        config_path = RESULT_ROOT / "config.json"
        progress_path = RESULT_ROOT / "per_case.jsonl"
        if args.resume:
            if not config_path.exists() or json.loads(config_path.read_text()) != config:
                raise RuntimeError("No matching resumable latent uncertainty run")
            rows = [json.loads(line) for line in progress_path.read_text().splitlines() if line]
            if [row["sample_id"] for row in rows] != [record["sample_id"]
                    for record in records[:len(rows)]]:
                raise RuntimeError("Saved validation prefix changed")
        else:
            if RESULT_ROOT.exists() or FIGURE_ROOT.exists():
                raise FileExistsError("Uncertainty output exists; use --resume")
            RESULT_ROOT.mkdir(parents=True)
            FIGURE_ROOT.mkdir(parents=True)
            (RESULT_ROOT / "example_maps").mkdir()
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            rows = []
    else:
        rows = []
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.5)
    model = DriftUNet(cin=19).to(device).eval()
    model.load_state_dict(checkpoint["model_state"])
    started = time.time()
    stop = 1 if args.smoke else len(records)
    for index in range(len(rows), stop):
        record = records[index]
        condition = load_condition(record)
        sos_gt, attenuation_gt = resampled_ground_truth(Path(record["gt_path"]))
        sos_samples, attenuation_samples = latent_draws(
            model, condition, args.draws, args.batch_size, 20261029 + index * 1000)
        sos_stats, sos_maps = analyze_channel(sos_samples, sos_gt)
        aa_stats, aa_maps = analyze_channel(attenuation_samples, attenuation_gt)
        row = {"sample_id": record["sample_id"], "phantom_id": record["phantom_id"],
               "z_offset_voxels": record["z_offset_voxels"],
               "sos": sos_stats, "attenuation": aa_stats}
        if args.smoke:
            print(json.dumps({"smoke": "passed", "case": row,
                              "peak_gpu_memory_gib": round(
                                  torch.cuda.max_memory_allocated() / 1024**3, 3)},
                             allow_nan=False), flush=True)
            return
        if index in DISPLAY_INDICES:
            np.savez_compressed(RESULT_ROOT / "example_maps" /
                                f"{record['sample_id']}.npz",
                                sos_target=sos_maps["target"],
                                sos_median=sos_maps["median"],
                                sos_absolute_error=sos_maps["absolute_error"],
                                sos_uncertainty=sos_maps["uncertainty"],
                                attenuation_target=aa_maps["target"],
                                attenuation_median=aa_maps["median"],
                                attenuation_absolute_error=aa_maps["absolute_error"],
                                attenuation_uncertainty=aa_maps["uncertainty"])
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        rows.append(row)
        if (index + 1) % 10 == 0 or index + 1 == len(records):
            print(json.dumps({"done": index + 1, "total": len(records),
                              "elapsed_seconds": round(time.time() - started, 1),
                              "running_mean_sos_spearman": float(np.mean(
                                  [r["sos"]["spearman"] for r in rows])),
                              "running_mean_aa_spearman": float(np.mean(
                                  [r["attenuation"]["spearman"] for r in rows]))}),
                  flush=True)
        del condition, sos_gt, attenuation_gt, sos_samples, attenuation_samples
    summary = summarize(rows, args.draws)
    summary["config"] = config
    summary["elapsed_this_invocation_seconds"] = round(time.time() - started, 1)
    summary_path = RESULT_ROOT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    figures = [str(plot_examples(records, modality, args.draws)) for modality in MODALITIES]
    figures.append(str(plot_summary(rows, summary)))
    print(json.dumps({"complete": str(summary_path), "figures": figures,
                      "sos_spearman": summary["modalities"]["sos"]["spearman"],
                      "attenuation_spearman": summary["modalities"]["attenuation"]["spearman"]},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
