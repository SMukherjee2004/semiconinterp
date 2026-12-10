"""Compare circuit fits and frozen regressors on fresh Drive sweeps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from benchmark_utils import file_record, parameter_metrics
from ssec_forward import (
    Figure3Circuit, LOG_LOWER, LOG_SPAN, LOWER_BOUNDS, TARGETS, UPPER_BOUNDS,
    from_log_scaled, spectral_objective,
)


ROOT = Path(__file__).resolve().parents[1]
KEY_PARAMETERS = ("Rav", "Ldv")
UNITS = {"Rav": "ohm", "Ldv": "nH"}
FIT_MODELS = ("circuit_full", "circuit_10pc", "circuit_20pc")
COMPARISONS = (
    ("circuit_20pc", "circuit_full"),
    ("circuit_20pc", "circuit_10pc"),
    ("circuit_20pc", "mlp_20pc"),
    ("mlp_20pc", "mlp_10pc"),
)
PROFILE_OFFSETS = {
    "Rav": (-0.2, -0.1, -0.05, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
    "Ldv": (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2),
}
FIT_BUDGET = 250
RETRY_BUDGET = 1000
TOLERANCES = {"ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10}


def verified_inputs(args):
    import torch

    from data_processing import build_feature_cols, load_raw_data
    from pca_component_ablation import TARGET_COLS, load_inputs
    from pca_noise_robustness import load_models, predict, require_close

    projection_run = args.projection_dir / "run_metadata.json"
    prior = json.loads(projection_run.read_text(encoding="utf-8"))
    config_path = args.ablation_dir / "run_metadata.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = {
        "raw": args.data_dir / "raw/data.npz",
        "ablation_config": config_path,
        "clean_predictions": args.ablation_dir / "test_predictions.csv",
        **{name: args.ablation_dir / f"matched_mlp_{name}.pt" for name in ("10pc", "20pc")},
    }
    for name, relative in (
        ("ssec_pca_final_v2.csv", "processed/ssec_pca_final_v2.csv"),
        ("ssec_pca_30pc_diag.csv", "processed/ssec_pca_30pc_diag.csv"),
        ("pca_score_scaler_params.npz", "pca_artifacts/pca_score_scaler_params.npz"),
        *((f"split_{split}_idx.npy", f"splits/split_{split}_idx.npy")
          for split in ("train", "val", "test")),
    ):
        paths[name] = args.data_dir / relative
    records = {name: file_record(path) for name, path in paths.items()}
    for name, record in records.items():
        if record["sha256"] != prior["input_files"][name]["sha256"]:
            raise ValueError(f"{name} differs from the verified prior run.")

    clean_scores, _, truth, scalers, log_idx, splits, _ = load_inputs(args.data_dir)
    train, _, test = splits
    pilot_rows = pd.read_csv(args.pilot_cases)["dataset_row"].to_numpy()
    if len(pilot_rows) == 0 or not np.isin(pilot_rows, test).all():
        raise ValueError("Pilot case IDs do not match the held-out split.")
    pool = np.setdiff1d(test, pilot_rows)
    if args.cases > len(pool):
        raise ValueError(f"The held-out pool excluding the pilot has {len(pool)} rows.")
    row_seed, start_seed, noise_seed, profile_seed, bootstrap_seed = (
        np.random.SeedSequence(args.seed).spawn(5)
    )
    rows = np.sort(np.random.default_rng(row_seed).choice(pool, args.cases, replace=False))
    profile_rows = np.sort(np.random.default_rng(profile_seed).choice(
        rows, args.profile_cases, replace=False
    ))
    starts = np.vstack((np.full(len(TARGETS), 0.5), np.random.default_rng(start_seed).uniform(
        0.1, 0.9, (args.starts - 1, len(TARGETS))
    )))
    df = load_raw_data(paths["raw"].parent)
    feature_cols, raw, _ = build_feature_cols(df.iloc[rows])
    labels = df.iloc[rows][list(TARGETS)].to_numpy(dtype=float)
    del df
    if not np.isfinite(raw).all() or not np.isfinite(labels).all():
        raise ValueError("The selected archive rows have nonfinite input or targets.")
    if np.any((labels < LOWER_BOUNDS) | (labels > UPPER_BOUNDS)):
        raise ValueError("A selected target is outside the circuit generator bounds.")
    require_close(labels, truth[rows][:, [TARGET_COLS.index(t) for t in TARGETS]],
                  "Raw and processed target rows", atol=1e-8, rtol=2e-7)
    projection_path = args.projection_dir / "pca20_projection.npz"
    with np.load(projection_path, allow_pickle=False) as projection:
        if not np.array_equal(feature_cols, projection["feature_columns"]):
            raise ValueError("Raw columns differ from the training-set projection order.")
        linear = projection["raw_delta_to_score_delta"]
        standardized = (raw - projection["feature_mean"]) / projection["feature_scale"]
        scores = ((standardized - projection["pca_mean"]) @ projection["basis"]
                  - projection["score_mean"]) / projection["score_std"]
    if linear.shape != (raw.shape[1], 20) or not np.isfinite(linear).all():
        raise ValueError("Expected a finite 20-component raw-input projection.")
    score_error = require_close(scores, clean_scores[rows, :20], "Rebuilt and saved PCA scores",
                                atol=2e-6, rtol=2e-5)
    # The QR basis whitens residuals for independent Gaussian noise in raw space.
    bases = {"circuit_full": None, **{
        f"circuit_{n}pc": np.linalg.qr(linear[:, :n], mode="reduced")[0] for n in (10, 20)
    }}
    freq_hz = 1e9 * np.array([float(col.rsplit("_", 1)[1].removesuffix("GHz"))
                             for col in feature_cols if col.startswith("S11_Re_")])
    sigma = args.relative_noise * prior["raw_training_rms"]
    perturbations = [np.zeros_like(raw), *(
        np.random.default_rng(seed).normal(0.0, sigma, raw.shape)
        for seed in noise_seed.spawn(args.noise_draws)
    )]

    torch.set_num_threads(1)
    device = torch.device("cpu")
    models = load_models(args.ablation_dir, config, device)
    saved = pd.read_csv(paths["clean_predictions"]).set_index("dataset_row", verify_integrity=True)
    if not np.array_equal(saved.index.to_numpy(), test):
        raise ValueError("The saved neural predictions do not match the held-out order.")
    neural = []
    checks = {"max_clean_score_difference": score_error}
    for draw, perturbation in enumerate(perturbations):
        predictions = predict(models, scores + perturbation @ linear, scalers, log_idx, device)
        for name, values in predictions.items():
            if draw == 0:
                columns = [f"{parameter}_{name}_pred" for parameter in KEY_PARAMETERS]
                checks[f"max_clean_{name}_prediction_difference"] = require_close(
                    values, saved.loc[rows, columns].to_numpy(), name, atol=2e-4, rtol=1e-5
                )
            neural.extend({"draw": draw, "dataset_row": int(row), "model": f"mlp_{name}",
                           **dict(zip(KEY_PARAMETERS, prediction))}
                          for row, prediction in zip(rows, values))
    records.update({name: file_record(path) for name, path in {
        "projection": projection_path, "projection_run": projection_run,
        "pilot_cases": args.pilot_cases,
    }.items()})
    metadata = {
        "forward_model": "Provisional reconstruction of Figure 3, pending ADS verification",
        "input_files": records,
        "checks": checks,
        "frequency_hz": [float(freq_hz.min()), float(freq_hz.max())],
        "frequency_points": len(freq_hz),
        "heldout_pool_size_excluding_pilot": len(pool),
        "seed": args.seed,
        "scipy_version": scipy.__version__,
        "torch_version": torch.__version__,
        "relative_noise": args.relative_noise,
        "raw_noise_sd": sigma,
        "noise_model": "Per-feature iid Gaussian, paired across methods",
        "observed_noise_rms_by_draw": [float(np.sqrt(np.mean(x**2))) for x in perturbations],
        "cases": len(rows),
        "noisy_draws": args.noise_draws,
        "profile_cases": profile_rows.tolist(),
        "profile_draw": 1,
        "profile_log_range_offsets": PROFILE_OFFSETS,
        "bounds": dict(zip(TARGETS, np.column_stack((LOWER_BOUNDS, UPPER_BOUNDS)).tolist())),
        "initial_starts_log_scaled": starts.tolist(),
        "initial_max_evaluations_per_start": FIT_BUDGET,
        "retry_max_evaluations": RETRY_BUDGET,
        "retry": "Restart the lowest-cost nonconverged solution with Jacobian scaling",
        "solvers": "Bounded least squares with analytic Jacobian and fixed tolerances",
        "bootstrap": "4000 sweep-level resamples, paired and conditional on these draws",
    }
    print(f"Verified {len(rows)} fresh Drive rows and PCA coordinates; "
          f"{args.noise_draws} shared noisy draws (raw SD {sigma:.3g}).", flush=True)
    return (rows, labels, freq_hz, bases, starts, raw, perturbations, neural,
            profile_rows, bootstrap_seed, metadata)


class CircuitFits:
    def __init__(self, freq_hz, bases, starts, sigma):
        self.circuit = Figure3Circuit(freq_hz)
        self.bases = bases
        self.starts = starts
        self.sigma = sigma

    def fit(self, task):
        row, draw, model, observation = task
        residual, jacobian = spectral_objective(
            self.circuit, observation, self.bases[model], self.sigma
        )
        initial = [least_squares(residual, start, jac=jacobian, bounds=(0.0, 1.0),
                                max_nfev=FIT_BUDGET, **TOLERANCES)
                   for start in self.starts]
        best = min(initial, key=lambda fit: fit.cost)
        retry = None
        if not best.success:
            retry = least_squares(residual, best.x, jac=jacobian, bounds=(0.0, 1.0),
                                  x_scale="jac", max_nfev=RETRY_BUDGET, **TOLERANCES)
            best = min((best, retry), key=lambda fit: (fit.cost, not fit.success))
        return {
            "dataset_row": int(row), "draw": draw, "model": model,
            **dict(zip(TARGETS, from_log_scaled(best.x))),
            "converged": bool(best.success), "solver_status": best.status,
            "initial_starts_converged": sum(fit.success for fit in initial),
            "retried": retry is not None,
            "total_nfev": sum(fit.nfev for fit in initial) + (retry.nfev if retry else 0),
            "sse_in_noise_variance": 2 * best.cost,
            "raw_feature_rmse": np.sqrt(np.mean((self.circuit.log_scaled_features(best.x)
                                                 - observation)**2)),
        }

    def profile(self, task):
        row, model, target, observation, physical, free_fit = task
        residual, jacobian = spectral_objective(
            self.circuit, observation, self.bases[model], self.sigma
        )
        index = TARGETS.index(target)
        free_columns = np.arange(len(TARGETS)) != index
        start = np.clip((np.log([free_fit[t] for t in TARGETS]) - LOG_LOWER) / LOG_SPAN, 0, 1)
        center = (np.log(physical[index]) - LOG_LOWER[index]) / LOG_SPAN[index]
        rows = []
        for offset in PROFILE_OFFSETS[target]:
            fixed = center + offset
            if fixed < 0 or fixed > 1:
                continue

            def unpack(x):
                full = np.empty(len(TARGETS))
                full[index] = fixed
                full[free_columns] = x
                return full

            fits = [
                least_squares(lambda x: residual(unpack(x)), nuisance_start, bounds=(0.0, 1.0),
                              jac=lambda x: jacobian(unpack(x))[:, free_columns], x_scale="jac",
                              max_nfev=FIT_BUDGET, **TOLERANCES)
                for nuisance_start in (start[free_columns], self.starts[0, free_columns])
            ]
            best = min(fits, key=lambda fit: fit.cost)
            if not best.success:
                retry = least_squares(lambda x: residual(unpack(x)), best.x, bounds=(0.0, 1.0),
                                      jac=lambda x: jacobian(unpack(x))[:, free_columns],
                                      x_scale="jac", max_nfev=RETRY_BUDGET, **TOLERANCES)
                best = min((best, retry), key=lambda fit: (fit.cost, not fit.success))
            nuisance_fixed = start.copy()
            nuisance_fixed[index] = fixed
            held_sse = np.linalg.norm(residual(nuisance_fixed))**2
            rows.append({"dataset_row": int(row), "draw": 1, "model": model, "parameter": target,
                         "log_range_offset": offset, "archive_true": physical[index],
                         "converged": bool(best.success), "sse_in_noise_variance": 2 * best.cost,
                         "other_parameters_fixed_sse_in_noise_variance": held_sse,
                         "free_fit_sse_in_noise_variance": free_fit["sse_in_noise_variance"],
                         **dict(zip(TARGETS, from_log_scaled(unpack(best.x))))})
        return rows


def local_sensitivity(fits, rows, labels):
    results = []
    for row, values in zip(rows, labels):
        x = (np.log(values) - LOG_LOWER) / LOG_SPAN
        channels = fits.circuit.log_scaled_jacobian(x) / fits.sigma
        for model, basis in fits.bases.items():
            jac = channels if basis is None else basis.T @ channels
            for target in KEY_PARAMETERS:
                index = TARGETS.index(target)
                effects = jac[:, index]
                others = np.delete(jac, index, axis=1)
                tradeoff, _, rank, _ = np.linalg.lstsq(others, effects, rcond=None)
                # The L2 norm here measures the local distinguishability of a
                # parameter change, in units of white raw-feature noise.
                direct = np.linalg.norm(effects)
                unique = np.linalg.norm(effects - others @ tradeoff)
                results.append({"dataset_row": int(row), "model": model, "parameter": target,
                                "nuisance_rank": rank, "fixed_others_norm": direct,
                                "refitted_others_norm": unique, "fraction_left": unique / direct,
                                **{f"offset_per_unit_{name}": -change for name, change in
                                   zip((t for t in TARGETS if t != target), tradeoff)}})
    return pd.DataFrame(results)


def summarize(results, n_draws, bootstrap_seed):
    per_draw = []
    for (draw, model), group in results.groupby(["draw", "model"]):
        actual = group[[f"{name}_true" for name in KEY_PARAMETERS]].to_numpy()
        predicted = group[list(KEY_PARAMETERS)].to_numpy()
        per_draw.append(parameter_metrics(actual, {model: predicted}, KEY_PARAMETERS)
                        .assign(draw=draw))
    metrics = pd.concat(per_draw, ignore_index=True)
    metrics["mae_unit"] = metrics["parameter"].map(UNITS)
    metrics["condition"] = np.where(metrics["draw"] == 0, "clean", "noisy")
    summary = metrics.groupby(["condition", "model", "parameter", "mae_unit"], as_index=False).agg(
        n_sweeps_per_draw=("n_test", "first"), n_draws=("draw", "size"), mae=("mae", "mean"),
        mape_pct=("mape_pct", "mean"), min_draw_mae=("mae", "min"), max_draw_mae=("mae", "max")
    )
    wide = results.set_index(["dataset_row", "draw", "model"])[list(KEY_PARAMETERS)].unstack("model")
    targets = results.drop_duplicates("dataset_row").set_index("dataset_row")
    truth = targets.loc[wide.index.get_level_values("dataset_row"), [f"{p}_true" for p in KEY_PARAMETERS]]
    truth.index = wide.index
    draws = wide.index.get_level_values("draw")
    generator = np.random.default_rng(bootstrap_seed)
    bootstrap_indices = generator.integers(0, len(targets), size=(4000, len(targets)))
    pairs = []
    for condition, mask in (("clean", draws == 0), ("noisy", draws != 0)):
        for target in KEY_PARAMETERS:
            true = truth.loc[mask, f"{target}_true"]
            for model, reference in COMPARISONS:
                first = (wide.loc[mask, (target, model)] - true).abs()
                second = (wide.loc[mask, (target, reference)] - true).abs()
                diff = (first - second).groupby("dataset_row").mean().to_numpy()
                pct = (100 * (first - second) / true).groupby("dataset_row").mean().to_numpy()
                lo, hi = np.quantile(diff[bootstrap_indices].mean(axis=1), [0.025, 0.975])
                pct_lo, pct_hi = np.quantile(pct[bootstrap_indices].mean(axis=1), [0.025, 0.975])
                pairs.append({"condition": condition, "model": model, "reference": reference,
                              "parameter": target, "mae_unit": UNITS[target], "n_sweeps": len(diff),
                              "n_draws": 1 if condition == "clean" else n_draws,
                              "mae_difference": diff.mean(), "mae_difference_ci_low": lo,
                              "mae_difference_ci_high": hi, "mape_difference_pp": pct.mean(),
                              "mape_difference_ci_low": pct_lo, "mape_difference_ci_high": pct_hi,
                              "lower_error_sweeps": (diff < 0).sum(), "tied_sweeps": (diff == 0).sum()})
    return metrics, summary, pd.DataFrame(pairs)


def plot_compensation(profiles, path):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    labels = ("Full spectrum", "10 PCs", "20 PCs")
    colors = ("#384357", "#ad4e19", "#00786d")
    for target, title, ax in zip(KEY_PARAMETERS, (r"$R_a$", r"$L_d$"), axes):
        span = LOG_SPAN[TARGETS.index(target)]
        data = profiles.loc[(profiles["parameter"] == target) & profiles["converged"]]
        # Use the same sweeps for all three curves at each offset.
        paired = data.pivot(index=["log_range_offset", "dataset_row"], columns="model",
                            values="delta_sse_in_noise_variance").reindex(columns=FIT_MODELS)
        median = paired.dropna().groupby("log_range_offset").median()
        if target == "Rav":
            median = median.loc[-0.02:0.02]
        shift = 100 * np.expm1(median.index.to_numpy() * span)
        for model, label, color in zip(FIT_MODELS, labels, colors):
            ax.plot(shift, median[model], marker="o", markersize=3, color=color, label=label)
        ax.set_title(title)
        ax.set_xlabel("Forced change from archived value (%)")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.grid(alpha=0.2)
        ax.axhline(0, color="#a5a5a5", linewidth=0.8)
    axes[0].set_ylabel("Increase in squared spectral residual\n(in units of noise variance)")
    axes[1].legend(loc="best", frameon=False)
    fig.suptitle("Fit error after allowing the other five elements to adjust")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def fit_worker(fitter, operation, task):
    global worker_fitter
    instance = worker_fitter if fitter is None else fitter
    return getattr(instance, operation)(task)


def init_worker(freq_hz, bases, starts, sigma):
    global worker_fitter, worker_thread_limit
    worker_thread_limit = threadpool_limits(limits=1)
    worker_fitter = CircuitFits(freq_hz, bases, starts, sigma)


def dispatch(pool, fitter, operation, tasks):
    if pool is None:
        return list(map(getattr(fitter, operation), tasks))
    return list(pool.map(fit_worker, [None] * len(tasks), [operation] * len(tasks), tasks, chunksize=2))


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} exists. Choose a new --output-dir.")
    (rows, labels, freq_hz, bases, starts, raw, perturbations, neural,
     profile_rows, bootstrap_seed, metadata) = verified_inputs(args)
    sigma = metadata["raw_noise_sd"]
    fitter = CircuitFits(freq_hz, bases, starts, sigma)
    observations = [raw + perturbation for perturbation in perturbations]
    cases = pd.DataFrame(labels, columns=[f"{target}_true" for target in TARGETS])
    cases.insert(0, "dataset_row", rows)
    cases["circuit_at_true_raw_feature_rmse"] = np.sqrt(np.mean(
        (np.vstack([fitter.circuit.features(y) for y in labels]) - raw)**2, axis=1
    ))
    sensitivity = local_sensitivity(fitter, rows, labels)
    pool = None if args.workers == 1 else ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker, initargs=(freq_hz, bases, starts, sigma)
    )
    try:
        fits = []
        for draw, sweeps in enumerate(observations):
            for model in FIT_MODELS:
                tasks = [(row, draw, model, observation) for row, observation in zip(rows, sweeps)]
                arm = dispatch(pool, fitter, "fit", tasks)
                fits.extend(arm)
                print(f"Draw {draw} | {model} | {sum(r['converged'] for r in arm)}/{len(rows)} "
                      f"converged, {sum(r['retried'] for r in arm)} retried.", flush=True)
        free_fits = {(fit["dataset_row"], fit["model"]): fit for fit in fits if fit["draw"] == 1}
        profile_tasks = [
            (row, model, target, observations[1][index], labels[index], free_fits[row, model])
            for index, row in enumerate(rows) if row in profile_rows
            for model in FIT_MODELS for target in KEY_PARAMETERS
        ]
        profiles = pd.DataFrame([row for group in dispatch(pool, fitter, "profile", profile_tasks)
                                 for row in group])
    finally:
        if pool is not None:
            pool.shutdown()
    profiles["delta_sse_in_noise_variance"] = (
        profiles["sse_in_noise_variance"] - profiles["free_fit_sse_in_noise_variance"]
    )
    profiles["sse_reduction_from_refitting"] = (
        profiles["other_parameters_fixed_sse_in_noise_variance"] - profiles["sse_in_noise_variance"]
    )
    results = pd.DataFrame([*fits, *neural]).merge(cases, on="dataset_row", validate="many_to_one")
    metrics, summary, comparisons = summarize(results, args.noise_draws, bootstrap_seed)
    args.output_dir.mkdir(parents=True)
    for name, frame in (
        ("case_ids", cases), ("predictions", results), ("per_draw_metrics", metrics),
        ("parameter_metrics", summary), ("paired_comparisons", comparisons),
        ("compensation_profiles", profiles), ("local_sensitivity", sensitivity),
    ):
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    plot_compensation(profiles, args.output_dir / "compensation_profiles.png")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--projection-dir", type=Path,
                        default=ROOT / "outputs/pca_noise_robustness_refined")
    parser.add_argument("--ablation-dir", type=Path, default=ROOT / "outputs/pca_component_ablation")
    parser.add_argument("--pilot-cases", type=Path,
                        default=ROOT / "outputs/circuit_fit_pilot_analytic/pilot_cases.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/circuit_fit_confirmation")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--cases", type=int, default=80)
    parser.add_argument("--noise-draws", type=int, default=3)
    parser.add_argument("--relative-noise", type=float, default=1e-6)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--profile-cases", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.cases, args.profile_cases, args.starts, args.noise_draws, args.workers) < 1:
        parser.error("Case, start, draw, and worker counts must be positive.")
    if args.profile_cases > args.cases or args.seed < 0:
        parser.error("Profile case count cannot exceed case count and seed must be nonnegative.")
    if not np.isfinite(args.relative_noise) or args.relative_noise <= 0:
        parser.error("Relative noise must be finite and positive.")
    try:
        with threadpool_limits(limits=1):
            run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
