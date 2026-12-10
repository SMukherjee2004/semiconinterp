"""Compare bounded Figure 3 circuit fits in raw, 10-PC and 20-PC space."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from benchmark_utils import file_record, parameter_metrics
from data_processing import build_feature_cols, load_raw_data
from ssec_forward import (
    CHANNELS,
    LOWER_BOUNDS,
    TARGETS,
    UPPER_BOUNDS,
    Figure3Circuit,
    from_log_scaled,
    spectral_objective,
)

ROOT = Path(__file__).resolve().parents[1]
NOMINAL_NOISE = 1e-6


def stratified_rows(targets, train_idx, test_idx, cases_per_corner, rng):
    joint = targets[:, [TARGETS.index("Rav"), TARGETS.index("Ldv")]]
    thresholds = np.quantile(joint[train_idx], [0.25, 0.75], axis=0)
    test = joint[test_idx]
    chosen = []
    for ra_regime in ("low", "high"):
        ra_mask = test[:, 0] <= thresholds[0, 0] if ra_regime == "low" else test[:, 0] >= thresholds[1, 0]
        for ld_regime in ("low", "high"):
            ld_mask = test[:, 1] <= thresholds[0, 1] if ld_regime == "low" else test[:, 1] >= thresholds[1, 1]
            candidates = test_idx[ra_mask & ld_mask]
            if len(candidates) < cases_per_corner:
                raise ValueError(f"Too few test rows in the {ra_regime}/{ld_regime} corner.")
            for row in sorted(rng.choice(candidates, size=cases_per_corner, replace=False)):
                chosen.append((int(row), ra_regime, ld_regime))
    return chosen, thresholds


def residual_metrics(residual):
    result = {"raw_feature_rmse": float(np.sqrt(np.mean(residual**2)))}
    blocks = residual.reshape(3, 2, -1)
    for channel, block in zip(CHANNELS, blocks):
        result[f"{channel}_complex_rmse"] = float(np.sqrt(np.mean(np.sum(block**2, axis=0))))
    return result


def fit_spectrum(circuit, observation, basis, starts, residual_scale):
    residual, jacobian = spectral_objective(circuit, observation, basis, residual_scale)
    solutions = [
        least_squares(residual, start, bounds=(0.0, 1.0), jac=jacobian,
                      ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=250)
        for start in starts
    ]
    best = min(solutions, key=lambda fit: fit.cost)
    return from_log_scaled(best.x), best, sum(solution.success for solution in solutions)


def load_replay_predictions(path, test_rows, physical, selected, defaults):
    table = pd.read_csv(path)
    if not np.array_equal(table["sample_idx"].to_numpy(), np.arange(len(test_rows))):
        raise ValueError(f"{path} does not follow the test split order.")
    rows_at = {int(row): pos for pos, row in enumerate(test_rows)}
    wanted = table.iloc[[rows_at[row] for row, _, _ in selected]]
    predictions = []
    for j, target in enumerate(TARGETS):
        pred_col = f"{target}_pred"
        if pred_col not in wanted and target in defaults:
            predictions.append(np.full(len(wanted), defaults[target]))
            continue
        if not np.allclose(wanted[f"{target}_true"], physical[:, j], atol=1e-6, rtol=2e-6):
            raise ValueError(f"{path} has mismatched labels for {target}.")
        predictions.append(wanted[pred_col].to_numpy(dtype=float))
    return np.column_stack(predictions)


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists. Choose a new --output-dir.")
    raw_path = args.data_dir / "raw" / "data.npz"
    if not raw_path.is_file():
        raise FileNotFoundError(f"The primary raw archive is missing: {raw_path}")
    prior_path = args.projection_dir / "run_metadata.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    raw_record = file_record(raw_path)
    if raw_record["sha256"] != prior["input_files"]["raw"]["sha256"]:
        raise ValueError("Raw archive differs from the verified 20-PC projection input.")

    splits = {}
    inputs = {"raw": raw_record, "projection_run": file_record(prior_path)}
    for split in ("train", "test"):
        path = args.data_dir / "splits" / f"split_{split}_idx.npy"
        splits[split] = np.load(path, allow_pickle=False)
        record = file_record(path)
        if record["sha256"] != prior["input_files"][path.name]["sha256"]:
            raise ValueError(f"{split} split differs from the verified projection run.")
        inputs[split] = record

    df = load_raw_data(raw_path.parent)
    labels = df[list(TARGETS)].to_numpy(dtype=float)
    if not np.isfinite(labels).all() or (
        (labels < LOWER_BOUNDS) | (labels > UPPER_BOUNDS)
    ).any():
        raise ValueError("The archive labels fall outside the circuit generator bounds.")
    train_idx, test_idx = splits["train"], splits["test"]
    selection_seed, start_seed, noise_seed = np.random.SeedSequence(args.seed).spawn(3)
    selected, thresholds = stratified_rows(
        labels, train_idx, test_idx, args.cases_per_corner, np.random.default_rng(selection_seed)
    )
    rows = [row for row, _, _ in selected]
    physical = labels[rows]
    feature_cols, archived, _ = build_feature_cols(df.iloc[rows])
    del df
    if not np.isfinite(archived).all():
        raise ValueError("The selected archive sweeps contain non-finite values.")

    projection_path = args.projection_dir / "pca20_projection.npz"
    inputs["projection"] = file_record(projection_path)
    with np.load(projection_path, allow_pickle=False) as projection:
        if not np.array_equal(feature_cols, projection["feature_columns"]):
            raise ValueError("Raw feature order differs from the verified PCA projection.")
        linear_map = projection["raw_delta_to_score_delta"]
    if linear_map.shape != (len(feature_cols), 20):
        raise ValueError("Expected a verified 20-component projection.")
    # A = Q R. In raw white noise the PCA-space covariance is proportional to
    # A^T A. Projecting raw residuals onto Q is equivalent to whitening r @ A,
    # and avoids inversion of the highly ill-conditioned score covariance.
    basis = {name: np.linalg.qr(linear_map[:, :n], mode="reduced")[0]
             for name, n in (("10pc", 10), ("20pc", 20))}
    freq_hz = 1e9 * np.array([float(col.rsplit("_", 1)[1].removesuffix("GHz"))
                             for col in feature_cols if col.startswith("S11_Re_")])
    circuit = Figure3Circuit(freq_hz)
    reference = np.vstack([circuit.features(row) for row in physical])
    discrepancy = archived - reference
    observed_floor = residual_metrics(discrepancy.reshape(len(rows), 6, -1)
                                     .transpose(1, 0, 2).reshape(-1))
    noise_sigma = args.relative_noise * prior["raw_training_rms"]
    noise = np.random.default_rng(noise_seed).normal(0.0, noise_sigma, archived.shape)
    starts = np.vstack((np.full(6, 0.5),
                        np.random.default_rng(start_seed).uniform(0.1, 0.9, (args.starts - 1, 6))))

    print(f"Pilot sweeps: {len(rows)} | generated from the provisional Figure 3 evaluator",
          flush=True)
    print(f"Archive vs circuit RMSE at archived labels: {observed_floor['raw_feature_rmse']:.3g}"
          f" | injected raw-feature SD: {noise_sigma:.3g}", flush=True)
    fits, scores = [], []
    for source, clean in (("drive_archive", archived), ("figure3_control", reference)):
        for relative_noise, observations in ((0.0, clean), (args.relative_noise, clean + noise)):
            for arm, projector in (("full_spectrum", None), *basis.items()):
                fitted = []
                for row, measured in zip(rows, observations):
                    values, opt, n_converged = fit_spectrum(circuit, measured, projector, starts,
                                                           noise_sigma)
                    fitted.append(values)
                    fits.append({
                        "source": source, "noise_relative_rms": relative_noise, "model": arm,
                        "dataset_row": row, "converged": opt.success,
                        "n_starts_converged": n_converged, "optimizer_nfev": opt.nfev,
                        "objective_rms_in_noise_sd": np.sqrt(2 * opt.cost / len(opt.fun)),
                        **residual_metrics(circuit.features(values) - measured),
                        **dict(zip(TARGETS, values)),
                    })
                table = parameter_metrics(physical, {arm: np.asarray(fitted)}, TARGETS)
                scores.append(table.assign(source=source, noise_relative_rms=relative_noise))
                print(f"{source} | noise {relative_noise:g} | {arm} complete", flush=True)

    ld_median = float(np.median(labels[train_idx, TARGETS.index("Ldv")]))
    replay_rows = []
    for name, path, defaults in (
        ("PIAE", args.piae_predictions, {"Ldv": ld_median}),
        ("CVAE", args.cvae_predictions, {}),
    ):
        inputs[f"{name.lower()}_predictions"] = file_record(path)
        values = load_replay_predictions(path, test_idx, physical, selected, defaults)
        for row, estimate, measured in zip(rows, values, archived):
            replay_rows.append({
                "estimator": name, "dataset_row": row, **dict(zip(TARGETS, estimate)),
                **residual_metrics(circuit.features(estimate) - measured),
            })
    agreement = pd.DataFrame([
        {"dataset_row": row, **residual_metrics(error)}
        for row, error in zip(rows, discrepancy)
    ])
    selected_rows = pd.DataFrame(selected, columns=["dataset_row", "ra_regime", "ld_regime"])
    for j, target in enumerate(TARGETS):
        selected_rows[f"{target}_true"] = physical[:, j]

    args.output_dir.mkdir(parents=True)
    selected_rows.to_csv(args.output_dir / "pilot_cases.csv", index=False)
    agreement.to_csv(args.output_dir / "forward_agreement.csv", index=False)
    metrics = pd.concat(scores, ignore_index=True)
    metrics.to_csv(args.output_dir / "parameter_metrics.csv", index=False)
    pd.DataFrame(fits).to_csv(args.output_dir / "fit_predictions.csv", index=False)
    pd.DataFrame(replay_rows).to_csv(args.output_dir / "circuit_replay.csv", index=False)
    settings = {
        "forward_model": "Provisional independent reconstruction of thesis Figure 3; executed ADS netlist not available",
        "comparison_sources": {
            "drive_archive": "Primary Drive archive, labels and spectra as stored",
            "figure3_control": "Same parameter labels and noise draws, ideal spectra from the provisional forward evaluator",
        },
        "seed": args.seed,
        "relative_noise": args.relative_noise,
        "raw_noise_sd": noise_sigma,
        "frequency_points": len(freq_hz),
        "frequency_min_hz": float(freq_hz.min()),
        "frequency_max_hz": float(freq_hz.max()),
        "scipy_version": scipy.__version__,
        "bounds": dict(zip(TARGETS, np.stack((LOWER_BOUNDS, UPPER_BOUNDS), axis=1).tolist())),
        "starts_log_scaled": starts.tolist(),
        "training_quartiles_ra_ld": thresholds.tolist(),
        "archive_agreement": observed_floor,
        "piae_replay_fixed_ld_nh": ld_median,
        "input_files": inputs,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    selected_metrics = metrics[metrics["parameter"].isin(("Rav", "Ldv"))]
    print(selected_metrics[["source", "noise_relative_rms", "model", "parameter", "mae"]]
          .to_string(index=False, formatters={"noise_relative_rms": lambda x: f"{x:g}",
                                              "mae": lambda x: f"{x:.6g}"}))
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--projection-dir", type=Path,
                        default=ROOT / "outputs" / "pca_noise_robustness_refined")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "circuit_fit_pilot")
    parser.add_argument("--piae-predictions", type=Path,
                        default=ROOT / "outputs/csv/piae/piae_parity_test.csv")
    parser.add_argument("--cvae-predictions", type=Path,
                        default=ROOT / "outputs/csv/cvae/cvae_parity_test.csv")
    parser.add_argument("--cases-per-corner", type=int, default=5)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--relative-noise", type=float, default=NOMINAL_NOISE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.cases_per_corner, args.starts, args.cpu_threads) < 1:
        parser.error("Case, start and CPU thread counts must be positive")
    if not np.isfinite(args.relative_noise) or args.relative_noise <= 0 or args.seed < 0:
        parser.error("Relative noise must be finite and positive and the seed nonnegative")
    try:
        with threadpool_limits(limits=args.cpu_threads):
            run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
