"""Test the 10-PC and 20-PC regressors under paired raw S-parameter noise."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from benchmark_utils import file_record, parameter_metrics
from data_processing import build_feature_cols, load_raw_data
from matched_baseline import MatchedRegressor, ROOT, predict_physical
from pca_component_ablation import (
    INPUT_DIM,
    TARGETS,
    TARGET_IDX,
    UNITS,
    MaskedRegressor,
    load_inputs,
)

MODELS = {"10pc": 10, "20pc": 20}
DEFAULT_LEVELS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3)


def require_close(actual, expected, label, *, atol, rtol):
    if actual.shape != expected.shape:
        raise ValueError(f"{label} have different shapes: {actual.shape} and {expected.shape}.")
    max_error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise ValueError(f"{label} do not agree. Maximum absolute difference: {max_error:.6g}.")
    return max_error


def restore_projection(raw, splits, archived_scores, processing):
    train_idx, val_idx, test_idx = splits
    n_components = max(MODELS.values())
    score_mean = np.asarray(processing["score_mean"])[:n_components]
    score_std = np.asarray(processing["score_std"])[:n_components]
    train = raw[train_idx]
    train_rms = float(np.linalg.norm(train) / np.sqrt(train.size))
    scaler = StandardScaler(copy=False).fit(train)
    scaler.transform(train)
    print(f"Refitting {n_components}-PC coordinates on {len(train)} training rows.", flush=True)
    pca = PCA(n_components=n_components, svd_solver="full").fit(train)

    # PCA component signs are arbitrary. Resolve them from training scores only.
    train_scores = pca.transform(train)
    signs = np.where(np.sum(train_scores * archived_scores[train_idx, :n_components], axis=0)
                     < 0, -1.0, 1.0)
    train_scores = (train_scores * signs - score_mean) / score_std
    train_error = require_close(train_scores, archived_scores[train_idx, :n_components],
                                "Rebuilt and archived training scores", atol=2e-6, rtol=2e-5)
    del train

    holdout = np.concatenate((val_idx, test_idx))
    holdout_scores = (
        pca.transform(scaler.transform(raw[holdout])) * signs - score_mean
    ) / score_std
    holdout_error = require_close(
        holdout_scores, archived_scores[holdout, :n_components],
        "Rebuilt and archived validation/test scores", atol=2e-6, rtol=2e-5,
    )
    aligned_basis = pca.components_.T * signs
    linear_map = (aligned_basis / scaler.scale_[:, None]) / score_std
    projection = {
        "feature_mean": scaler.mean_,
        "feature_scale": scaler.scale_,
        "pca_mean": pca.mean_,
        "basis": aligned_basis,
        "score_mean": score_mean,
        "score_std": score_std,
        "raw_delta_to_score_delta": linear_map,
    }
    errors = {"train_max_abs_score_difference": train_error,
              "heldout_max_abs_score_difference": holdout_error}
    return holdout_scores[len(val_idx):], train_rms, projection, errors


def load_models(path, config, device):
    models = {}
    for name, n_components in MODELS.items():
        archive = torch.load(path / f"matched_mlp_{name}.pt", weights_only=True,
                             map_location="cpu")
        if archive["config"] != config or archive["run"] != config["runs"][name]:
            raise ValueError(f"{name} checkpoint does not belong to the supplied ablation run.")
        model = MaskedRegressor(MatchedRegressor(INPUT_DIM, output_dim=len(TARGETS)), n_components)
        model.load_state_dict(archive["model_state_dict"])
        if not torch.equal(model.visible, torch.arange(INPUT_DIM) < n_components):
            raise ValueError(f"{name} checkpoint has an unexpected input mask.")
        models[name] = model.to(device).eval()
    return models


def predict(models, scores, scalers, log_idx, device):
    padded = np.zeros((len(scores), INPUT_DIM), dtype=np.float32)
    padded[:, :scores.shape[1]] = scores
    return {
        name: predict_physical(model, padded, scalers, log_idx, device,
                               target_idx=TARGET_IDX)[:, TARGET_IDX]
        for name, model in models.items()
    }


def trial_metrics(truth, predictions, low_ra, level, draw):
    all_rows = parameter_metrics(truth, predictions, TARGETS).assign(scope="all_test")
    low_predictions = {name: value[low_ra, :1] for name, value in predictions.items()}
    low_rows = parameter_metrics(truth[low_ra, :1], low_predictions, TARGETS[:1])
    low_rows["scope"] = "lowest_training_ra_quartile"
    trial = pd.concat([all_rows, low_rows], ignore_index=True)
    return trial.assign(noise_relative_rms=level, draw=draw)


def plot_noise(path, summary, levels):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    positive_levels = levels[1:]
    first_decade = int(np.ceil(np.log10(positive_levels[0])))
    last_decade = int(np.floor(np.log10(positive_levels[-1])))
    tick_step = max(1, (last_decade - first_decade) // 5)
    decades = list(range(first_decade, last_decade + 1, tick_step))
    ticks = [0.0, *(10.0**power for power in decades)]
    tick_labels = ["0", *(rf"$10^{{{power}}}$" for power in decades)]
    if not decades:
        ticks.append(positive_levels[-1])
        tick_labels.append(f"{positive_levels[-1]:.3g}")
    for ax, target, label in zip(axes, TARGETS, (r"$R_a$", r"$L_d$")):
        values = summary[(summary["parameter"] == target) & (summary["scope"] == "all_test")]
        for name, color, marker in [("10pc", "#1f77b4", "o"), ("20pc", "#b65327", "s")]:
            rows = values[values["model"] == name].sort_values("noise_relative_rms")
            mean = rows["mae_mean"].to_numpy()
            std = rows["mae_sd_across_draws"].to_numpy()
            ax.plot(levels, mean, marker=marker, color=color, label=f"{MODELS[name]} PCs")
            ax.fill_between(levels, np.maximum(mean - std, 0), mean + std,
                            color=color, alpha=0.15)
        baseline = values.loc[values["model"] == "training_median", "mae_mean"].iloc[0]
        ax.axhline(baseline, linestyle="--", color="0.45", label="Training median")
        ax.set_xscale("symlog", linthresh=positive_levels[0] / 2)
        ax.set_xlim(-positive_levels[0] * 0.12, positive_levels[-1] * 1.4)
        ax.set_xticks(ticks, tick_labels)
        ax.set_xlabel("Noise SD relative to training RMS")
        ax.set_ylabel(f"{label} MAE ({UNITS[target]})")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists. Choose a new --output-dir.")
    raw_path = args.data_dir / "raw" / "data.npz"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Place the raw Drive archive at {raw_path}.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or --device auto.")
    torch.set_num_threads(args.cpu_threads)

    config_path = args.ablation_dir / "run_metadata.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    archived, _, truth, scalers, log_idx, splits, processing = load_inputs(args.data_dir)
    for name, record in processing["input_files"].items():
        if record["sha256"] != config["input_files"][name]["sha256"]:
            raise ValueError(f"{name} differs from the input used for the clean ablation.")
    if config["targets"] != list(TARGETS) or config["input_dim"] != INPUT_DIM:
        raise ValueError("The clean ablation used a different model configuration.")
    train_idx, _, test_idx = splits
    models = load_models(args.ablation_dir, config, device)
    feature_cols, raw, raw_targets = build_feature_cols(load_raw_data(raw_path.parent))
    require_close(raw_targets, truth, "Raw and archived parameter rows", atol=1e-9, rtol=1e-12)
    if not np.isfinite(raw).all():
        raise ValueError("Raw S-parameters must be finite.")

    clean, train_rms, projection, checks = restore_projection(raw, splits, archived, processing)
    saved_path = args.ablation_dir / "test_predictions.csv"
    saved = pd.read_csv(saved_path)
    if not np.array_equal(saved["dataset_row"].to_numpy(), test_idx):
        raise ValueError("Saved clean predictions are in a different test row order.")
    clean_predictions = predict(models, clean, scalers, log_idx, device)
    for name, values in clean_predictions.items():
        expected = saved[[f"{target}_{name}_pred" for target in TARGETS]].to_numpy()
        checks[f"{name}_max_abs_clean_prediction_difference"] = require_close(
            values, expected, f"{name} rebuilt and original clean predictions",
            atol=2e-4, rtol=5e-5,
        )
    print("Verified raw row alignment, reconstructed PCA scores and clean predictions.", flush=True)

    test_truth = truth[test_idx][:, TARGET_IDX]
    low_ra_threshold = config["training_ra_quartiles_ohm"][0]
    low_ra = test_truth[:, 0] <= low_ra_threshold
    if not low_ra.any():
        raise ValueError("No test rows fall in the lowest training Ra quartile.")
    median = np.median(truth[train_idx][:, TARGET_IDX], axis=0)
    reference = np.broadcast_to(median, test_truth.shape)
    trials = [trial_metrics(test_truth, {**clean_predictions, "training_median": reference},
                            low_ra, 0.0, 0)]
    rng = np.random.default_rng(args.seed)
    linear_map = projection["raw_delta_to_score_delta"]
    for draw in range(1, args.draws + 1):
        # By linearity this is equivalent to adding noise to raw features first.
        # Project each unit-variance draw once and share it across PC counts and levels.
        raw_noise = rng.standard_normal((len(test_idx), len(feature_cols)))
        score_noise = raw_noise @ linear_map
        for level in args.levels[1:]:
            scores = clean + (train_rms * level) * score_noise
            predictions = predict(models, scores, scalers, log_idx, device)
            trials.append(trial_metrics(test_truth, {**predictions, "training_median": reference},
                                       low_ra, level, draw))
        print(f"Completed noise draw {draw}/{args.draws}.", flush=True)

    trial_table = pd.concat(trials, ignore_index=True)
    summary = trial_table.groupby(["noise_relative_rms", "model", "parameter", "scope"],
                                  sort=True, as_index=False).agg(
        n_test=("n_test", "first"),
        draws=("draw", "nunique"),
        mae_mean=("mae", "mean"),
        mae_sd_across_draws=("mae", "std"),
        mape_pct_mean=("mape_pct", "mean"),
        p95_relative_error_pct_mean=("p95_relative_error_pct", "mean"),
    )
    summary["mae_sd_across_draws"] = summary["mae_sd_across_draws"].fillna(0)
    summary["mae_unit"] = summary["parameter"].map(UNITS)
    args.output_dir.mkdir(parents=True)
    trial_table.to_csv(args.output_dir / "trial_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "noise_metrics.csv", index=False)
    np.savez(args.output_dir / "pca20_projection.npz", feature_columns=np.asarray(feature_cols),
             **projection)
    plot_noise(args.output_dir / "noise_vs_error.png", summary, args.levels)
    settings = {
        "noise_model": "independent Gaussian noise on raw real and imaginary S-parameter features",
        "noise_seed": args.seed,
        "noise_draws_per_nonzero_level": args.draws,
        "noise_relative_rms_levels": args.levels,
        "raw_training_rms": train_rms,
        "training_ra_first_quartile_ohm": low_ra_threshold,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "checks": checks,
        "input_files": {
            "raw": file_record(raw_path),
            "ablation_config": file_record(config_path),
            "clean_predictions": file_record(saved_path),
            **{name: file_record(args.ablation_dir / f"matched_mlp_{name}.pt") for name in MODELS},
            **processing["input_files"],
        },
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    shown = summary[(summary["scope"] == "all_test") & (summary["model"] != "training_median")]
    print(shown[["noise_relative_rms", "model", "parameter", "mae_mean", "mae_unit"]]
          .to_string(index=False, formatters={
              "noise_relative_rms": lambda value: f"{value:.6g}",
              "mae_mean": lambda value: f"{value:.4f}",
          }))
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--ablation-dir", type=Path,
                        default=ROOT / "outputs" / "pca_component_ablation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "pca_noise_robustness")
    parser.add_argument("--levels", nargs="+", type=float, default=DEFAULT_LEVELS)
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.draws < 1 or args.cpu_threads < 1:
        parser.error("--draws and --cpu-threads must be positive")
    if not np.isfinite(args.levels).all() or min(args.levels) < 0:
        parser.error("Noise levels must be finite and nonnegative")
    args.levels = sorted(set(args.levels) | {0.0})
    if len(args.levels) < 2:
        parser.error("Provide at least one positive noise level")
    try:
        with threadpool_limits(limits=args.cpu_threads):
            run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
