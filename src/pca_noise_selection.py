"""Calibrate a 10/20-PC switch on validation and test it with fresh raw noise."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from benchmark_utils import file_record
from data_processing import build_feature_cols, load_raw_data
from matched_baseline import ROOT
from pca_component_ablation import TARGETS, TARGET_IDX, UNITS, load_inputs
from pca_noise_robustness import MODELS, load_models, predict, require_close, trial_metrics

# The finer grid near the reversal comes from the preceding robustness experiment.
VALIDATION_LEVELS = (
    0.0, 1e-8, 3e-8, 1e-7, 2e-7, 3e-7, 4e-7, 5e-7, 6e-7, 8e-7,
    1e-6, 1e-5, 1e-4, 1e-3,
)
TEST_LEVELS = (
    0.0, 1e-8, 1e-7, 1.5e-7, 2.5e-7, 3e-7, 3.5e-7, 4.5e-7, 5.5e-7,
    7e-7, 9e-7, 1e-6, 1e-5, 1e-4, 1e-3,
)
VALIDATION_SEED = 73251
TEST_SEED = 98123


def fit_switch(levels, mae10, mae20):
    """Minimize validation loss for a single switch from 20 PCs to 10 PCs."""
    # Candidate k uses 20 PCs at the first k levels and 10 at all later levels.
    # The all-10 candidate comes first, so exact ties favor fewer PCs.
    delta_cost = np.r_[0.0, np.cumsum(mae20 - mae10)]
    n_low = int(np.argmin(delta_cost))
    if n_low == 0:
        return {"mode": "always_10"}
    if n_low == len(levels):
        return {"mode": "always_20"}
    lower, upper = levels[n_low - 1], levels[n_low]
    cutoff = float(np.sqrt(lower * upper)) if lower else 0.0
    return {
        "mode": "threshold",
        "max_relative_rms_for_20pc": cutoff,
        "last_validation_20pc_level": lower,
        "first_validation_10pc_level": upper,
    }


def choose(rule, noise_level):
    if rule["mode"] == "always_20":
        return "20pc"
    if rule["mode"] == "always_10":
        return "10pc"
    return "20pc" if noise_level <= rule["max_relative_rms_for_20pc"] else "10pc"


def evaluate_split(models, device, clean, truth, low_ra, median, scalers, log_idx,
                   linear_map, raw_rms, levels, draws, seed, decisions=None):
    reference = np.broadcast_to(median, truth.shape)
    rng = np.random.default_rng(seed)
    trials = []
    for draw in range(draws + 1):
        if draw == 0:
            active_levels = (0.0,)
            score_noise = 0.0
        else:
            active_levels = levels[1:]
            # For a fixed affine PCA transform, applying A to raw Gaussian noise
            # gives exactly the score change from injecting it before preprocessing.
            noise = rng.standard_normal((len(truth), linear_map.shape[0]))
            score_noise = noise @ linear_map
        for level in active_levels:
            scores = clean + (raw_rms * level) * score_noise
            predictions = predict(models, scores, scalers, log_idx, device)
            predictions["training_median"] = reference
            if decisions is not None:
                selection = decisions[level]
                predictions["shared_choice"] = predictions[selection["shared_model"]]
                predictions["per_parameter_choice"] = np.column_stack([
                    predictions[selection[f"{target}_model"]][:, i]
                    for i, target in enumerate(TARGETS)
                ])
            trials.append(trial_metrics(truth, predictions, low_ra, level, draw))
        if draw:
            print(f"  noise draw {draw}/{draws}", flush=True)
    result = pd.concat(trials, ignore_index=True)
    result["scope"] = result["scope"].replace({"all_test": "all_cases"})
    return result


def summarize(trials):
    summary = trials.groupby(["noise_relative_rms", "model", "parameter", "scope"],
                             sort=True, as_index=False).agg(
        n_cases=("n_test", "first"),
        draws=("draw", "nunique"),
        mae_mean=("mae", "mean"),
        mae_sd_across_draws=("mae", "std"),
        mape_pct_mean=("mape_pct", "mean"),
        p95_relative_error_pct_mean=("p95_relative_error_pct", "mean"),
    )
    summary["mae_sd_across_draws"] = summary["mae_sd_across_draws"].fillna(0)
    summary["mae_unit"] = summary["parameter"].map(UNITS)
    return summary


def verify_projection(data_dir, projection_path, raw_record, archived_scores, truth, splits):
    raw_path = data_dir / "raw" / "data.npz"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw Drive archive is missing: {raw_path}")
    record = file_record(raw_path)
    if record["sha256"] != raw_record["sha256"]:
        raise ValueError("The raw archive differs from the one used to verify the PCA projection.")
    columns, raw, raw_truth = build_feature_cols(load_raw_data(raw_path.parent))
    require_close(raw_truth, truth, "Raw and archived parameter rows", atol=1e-9, rtol=1e-12)
    with np.load(projection_path, allow_pickle=False) as projection:
        if not np.array_equal(np.asarray(columns), projection["feature_columns"]):
            raise ValueError("Raw channel and frequency order differs from the PCA projection.")
        holdout = np.concatenate((splits[1], splits[2]))
        standardized = (raw[holdout] - projection["feature_mean"]) / projection["feature_scale"]
        clean = ((standardized - projection["pca_mean"]) @ projection["basis"]
                 - projection["score_mean"]) / projection["score_std"]
        linear = projection["raw_delta_to_score_delta"]
        reconstructed_linear = (
            projection["basis"] / projection["feature_scale"][:, None]
        ) / projection["score_std"]
        require_close(linear, reconstructed_linear, "Saved and rebuilt PCA noise maps",
                      atol=1e-12, rtol=1e-12)
    error = require_close(clean, archived_scores[holdout, :20],
                          "Cached and archived validation/test scores", atol=2e-6, rtol=2e-5)
    n_val = len(splits[1])
    return clean[:n_val], clean[n_val:], linear, error, record


def policy_comparison(summary, training_median_mae):
    all_cases = summary[summary["scope"] == "all_cases"]
    broad = all_cases.assign(level_range="all_tested_levels")
    transition = all_cases[all_cases["noise_relative_rms"].between(1e-7, 1e-6)]
    table = pd.concat([broad, transition.assign(level_range="transition")])
    stacked = table.pivot(index=["level_range", "noise_relative_rms", "model"],
                          columns="parameter", values="mae_mean").reset_index()
    stacked["mean_normalized_mae"] = (
        stacked[list(TARGETS)].to_numpy() / training_median_mae
    ).mean(axis=1)
    return stacked.groupby(["level_range", "model"], as_index=False).agg(
        noise_levels=("noise_relative_rms", "size"),
        ra_mae_mean_ohm=("Rav", "mean"),
        ld_mae_mean_nh=("Ldv", "mean"),
        mean_normalized_mae=("mean_normalized_mae", "mean"),
    )


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists. Choose a new --output-dir.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device auto or --device cpu.")
    device = torch.device(device_name)
    torch.set_num_threads(args.cpu_threads)

    config_path = args.ablation_dir / "run_metadata.json"
    noise_path = args.noise_dir / "run_metadata.json"
    projection_path = args.noise_dir / "pca20_projection.npz"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    previous = json.loads(noise_path.read_text(encoding="utf-8"))
    inputs = {
        "ablation_config": file_record(config_path),
        "verified_noise_run": file_record(noise_path),
        "projection": file_record(projection_path),
        **{name: file_record(args.ablation_dir / f"matched_mlp_{name}.pt") for name in MODELS},
    }
    archived, _, truth, scalers, log_idx, splits, processing = load_inputs(args.data_dir)
    for name, record in {**processing["input_files"], **inputs}.items():
        if name in previous["input_files"] and record["sha256"] != previous["input_files"][name]["sha256"]:
            raise ValueError(f"{name} differs from the previous verified noise run.")
    val_scores, test_scores, linear, score_error, raw_record = verify_projection(
        args.data_dir, projection_path, previous["input_files"]["raw"], archived, truth, splits
    )
    models = load_models(args.ablation_dir, config, device)
    train_idx, val_idx, test_idx = splits
    train_truth = truth[train_idx][:, TARGET_IDX]
    val_truth = truth[val_idx][:, TARGET_IDX]
    test_truth = truth[test_idx][:, TARGET_IDX]
    median = np.median(train_truth, axis=0)
    median_mae = np.mean(np.abs(train_truth - median), axis=0)
    low_ra_limit = config["training_ra_quartiles_ohm"][0]
    raw_rms = previous["raw_training_rms"]

    if not (median_mae > 0).all():
        raise ValueError("Training-median MAE must be positive for both targets.")
    val_low_ra = val_truth[:, 0] <= low_ra_limit
    test_low_ra = test_truth[:, 0] <= low_ra_limit
    if not val_low_ra.any() or not test_low_ra.any():
        raise ValueError("Validation and test must each contain a low-Ra case.")
    print(f"Verified cached PCA coordinates (max difference {score_error:.3g}).", flush=True)
    print(f"Calibrating on {len(val_idx)} validation sweeps with seed {args.validation_seed}.",
          flush=True)
    validation = evaluate_split(
        models, device, val_scores, val_truth, val_low_ra, median, scalers, log_idx,
        linear, raw_rms, VALIDATION_LEVELS, args.validation_draws, args.validation_seed,
    )
    val_summary = summarize(validation)
    means = val_summary[val_summary["scope"] == "all_cases"].pivot(
        index="noise_relative_rms", columns=["model", "parameter"], values="mae_mean"
    ).loc[list(VALIDATION_LEVELS)]
    mae10 = means["10pc"][list(TARGETS)].to_numpy()
    mae20 = means["20pc"][list(TARGETS)].to_numpy()
    target_rules = {target: fit_switch(VALIDATION_LEVELS, mae10[:, i], mae20[:, i])
                    for i, target in enumerate(TARGETS)}
    shared_rule = fit_switch(VALIDATION_LEVELS, (mae10 / median_mae).mean(axis=1),
                             (mae20 / median_mae).mean(axis=1))
    decisions = {
        level: {"shared_model": choose(shared_rule, level),
                **{f"{target}_model": choose(rule, level)
                   for target, rule in target_rules.items()}}
        for level in TEST_LEVELS
    }
    rules = {"per_parameter": target_rules, "shared": shared_rule}
    print(f"Frozen validation rules: {json.dumps(rules)}", flush=True)
    print(f"Testing on {len(test_idx)} held-out sweeps with fresh noise seed {args.test_seed}.",
          flush=True)
    test = evaluate_split(
        models, device, test_scores, test_truth, test_low_ra, median, scalers, log_idx,
        linear, raw_rms, TEST_LEVELS, args.test_draws, args.test_seed, decisions,
    )
    test_summary = summarize(test)
    comparison = policy_comparison(test_summary, median_mae)
    selection = pd.DataFrame([{"noise_relative_rms": level, **decision}
                              for level, decision in decisions.items()])

    args.output_dir.mkdir(parents=True)
    val_summary.to_csv(args.output_dir / "validation_metrics.csv", index=False)
    test.to_csv(args.output_dir / "test_trial_metrics.csv", index=False)
    test_summary.to_csv(args.output_dir / "test_metrics.csv", index=False)
    comparison.to_csv(args.output_dir / "policy_comparison.csv", index=False)
    selection.to_csv(args.output_dir / "selection_by_level.csv", index=False)
    settings = {
        "rules": rules,
        "validation_objective": "equal weight per validation noise level; per-target MAE or mean MAE scaled by the training median benchmark",
        "noise_assumption": "known synthetic Gaussian noise level; no measurement noise estimator",
        "validation_levels": VALIDATION_LEVELS,
        "test_levels": TEST_LEVELS,
        "validation_seed": args.validation_seed,
        "test_seed": args.test_seed,
        "validation_draws": args.validation_draws,
        "test_draws": args.test_draws,
        "raw_training_rms": raw_rms,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "training_median_mae_normalizer": dict(zip(TARGETS, median_mae.tolist())),
        "first_training_ra_quartile_ohm": low_ra_limit,
        "verified_max_abs_score_difference": score_error,
        "input_files": {**inputs, **processing["input_files"], "raw": raw_record},
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    print(comparison.round(5).to_string(index=False))
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--ablation-dir", type=Path,
                        default=ROOT / "outputs" / "pca_component_ablation")
    parser.add_argument("--noise-dir", type=Path,
                        default=ROOT / "outputs" / "pca_noise_robustness_refined")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "pca_noise_selection")
    parser.add_argument("--validation-draws", type=int, default=5)
    parser.add_argument("--test-draws", type=int, default=10)
    parser.add_argument("--validation-seed", type=int, default=VALIDATION_SEED)
    parser.add_argument("--test-seed", type=int, default=TEST_SEED)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if min(args.validation_draws, args.test_draws, args.cpu_threads) < 1:
        parser.error("Draw counts and CPU threads must be positive")
    if min(args.validation_seed, args.test_seed) < 0 or args.validation_seed == args.test_seed:
        parser.error("Validation and test need distinct nonnegative RNG seeds")
    try:
        with threadpool_limits(limits=args.cpu_threads):
            run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
