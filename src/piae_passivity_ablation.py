"""Compare paired PIAE runs with the passivity penalty on and off."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from benchmark_utils import file_record, parameter_metrics, validate_data
from piae_model import (
    AUG_SIGMA,
    LOG_TARGETS,
    NF,
    PASSIVITY_RAMP_EPOCHS,
    PASSIVITY_WEIGHT,
    PHYS_WEIGHTS,
    TARGET_COLS,
    PIAE,
    _inverse,
    _load_data,
    _load_pca_buffers,
    train_piae,
)

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 256
LEARNING_RATE = 1e-3


def largest_singular_value(spectrum, n_freq=NF):
    """Return sigma_max(S) at each frequency, assuming reciprocal S12 = S21."""
    re11, im11, re21, im21, re22, im22 = spectrum.double().split(n_freq, dim=-1)
    s11 = torch.complex(re11, im11)
    s21 = torch.complex(re21, im21)
    s22 = torch.complex(re22, im22)

    # The squared singular values are the eigenvalues of the 2x2 Hermitian S^H S.
    a = s11.abs().square() + s21.abs().square()
    d = s22.abs().square() + s21.abs().square()
    b = s11.conj() * s21 + s21.conj() * s22
    mean_diagonal = (a + d) / 2
    spread = torch.hypot((a - d) / 2, b.abs())
    return (mean_diagonal + spread).sqrt()


@torch.inference_mode()
def evaluate(model, loader, scalers, log_idx, device, tolerance):
    model.eval()
    scaled_values = []
    sweep_rows = []
    for x, _ in loader:
        _, scaled, decoded, _ = model(x.to(device))
        scaled_values.append(scaled.cpu().numpy())
        sigma_max = largest_singular_value(decoded.cpu())
        if not torch.isfinite(sigma_max).all():
            raise ValueError("PIAE produced non-finite decoded spectra.")
        excess = (sigma_max - 1).clamp_min(0)
        violations = excess > tolerance
        sweep_rows.append(pd.DataFrame({
            "violating_frequency_points": violations.sum(dim=1).numpy(),
            "max_sigma": sigma_max.amax(dim=1).numpy(),
            "total_excess_at_violations": (excess * violations).sum(dim=1).numpy(),
        }))

    return _inverse(np.concatenate(scaled_values), scalers, log_idx), pd.concat(
        sweep_rows, ignore_index=True
    )


def passivity_summary(sweeps, tolerance):
    counts = sweeps["violating_frequency_points"]
    violating_sweeps = int((counts > 0).sum())
    violating_points = int(counts.sum())
    max_sigma = float(sweeps["max_sigma"].max())
    return {
        "n_test": len(sweeps),
        "n_frequencies": NF,
        "sigma_tolerance": tolerance,
        "violating_sweeps": violating_sweeps,
        "violating_sweeps_pct": 100 * violating_sweeps / len(sweeps),
        "violating_frequency_points": violating_points,
        "violating_frequency_points_pct": 100 * violating_points / (len(sweeps) * NF),
        "max_sigma": max_sigma,
        "max_excess_above_one": max(max_sigma - 1, 0.0),
        "mean_excess_at_violations": (
            sweeps["total_excess_at_violations"].sum() / violating_points
            if violating_points else 0.0
        ),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists. Choose a new --output-dir.")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or --device auto.")
    device = torch.device(device_name)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    pca_dir = args.data_dir / "pca_artifacts"
    proc_dir = args.data_dir / "processed"
    splits_dir = args.data_dir / "splits"
    x, y, scalers, log_idx, train_idx, val_idx, test_idx, dim_pca, pca_scaler = _load_data(
        pca_dir, proc_dir, splits_dir
    )
    validate_data(x, y, (train_idx, val_idx, test_idx))
    with pca_scaler:
        initial_model = PIAE(*_load_pca_buffers(pca_dir, pca_scaler), dim_pca=dim_pca)
    full_dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    training = Subset(full_dataset, train_idx.tolist())
    validation = Subset(full_dataset, val_idx.tolist())
    testing = Subset(full_dataset, test_idx.tolist())
    test_truth = _inverse(y[test_idx], scalers, log_idx)

    input_paths = [
        proc_dir / "ssec_pca_final_v2.csv",
        pca_dir / "pca_score_scaler_params.npz",
        pca_dir / "V_pca_bridge.npy",
        pca_dir / "mu_scaler_bridge.npy",
        pca_dir / "std_scaler_bridge.npy",
        pca_dir / "scaler_mean_bridge.npy",
        *(splits_dir / f"split_{name}_idx.npy" for name in ("train", "val", "test")),
    ]
    settings = {
        "input_files": {path.name: file_record(path) for path in input_paths},
        "seed": args.seed,
        "epochs": args.epochs,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cpu_threads": args.cpu_threads,
        "input_dim": dim_pca,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "augmentation_std": AUG_SIGMA,
        "targets": TARGET_COLS,
        "target_weights": PHYS_WEIGHTS,
        "passivity_ramp_epochs": PASSIVITY_RAMP_EPOCHS,
        "sigma_tolerance": args.tolerance,
        "checkpoint_metric": "validation MAPE across the five targets",
        "runs": {},
    }
    print(f"Device: {device} | {dim_pca} PCs | "
          f"{len(training)}/{len(validation)}/{len(testing)} train/validation/test",
          flush=True)

    models, checkpoints = {}, {}
    histories, passivity_rows = [], []
    predictions = {"sample_idx": np.arange(len(test_idx)), "dataset_row": test_idx}
    for i, name in enumerate(TARGET_COLS):
        predictions[f"{name}_true"] = test_truth[:, i]

    for name, weight in (("passivity_on", PASSIVITY_WEIGHT), ("passivity_off", 0.0)):
        print(f"\n{name}: maximum passivity weight {weight:g}", flush=True)
        model = deepcopy(initial_model).to(device)
        train_loader = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True,
                                  generator=torch.Generator().manual_seed(args.seed))
        val_loader = DataLoader(validation, batch_size=BATCH_SIZE)
        test_loader = DataLoader(testing, batch_size=BATCH_SIZE)
        # train_piae also resets the augmentation RNG to the same seed for each run.
        model, history, best_epoch = train_piae(
            model, train_loader, val_loader, scalers, log_idx,
            device, epochs=args.epochs, lr=LEARNING_RATE, seed=args.seed,
            passivity_weight=weight,
        )
        values, sweeps = evaluate(model, test_loader, scalers, log_idx, device, args.tolerance)
        models[name] = values
        for i, target in enumerate(TARGET_COLS):
            predictions[f"{target}_{name}_pred"] = values[:, i]
        for column in sweeps:
            predictions[f"{name}_{column}"] = sweeps[column].to_numpy()
        passivity_rows.append({
            "model": name, "max_passivity_weight": weight,
            **passivity_summary(sweeps, args.tolerance),
        })
        histories.append(pd.DataFrame({
            "model": name, "epoch": range(1, args.epochs + 1), **history,
        }))
        settings["runs"][name] = {
            "max_passivity_weight": weight,
            "best_epoch": best_epoch,
            "best_val_mape_pct": history["val_mape"][best_epoch - 1],
        }
        checkpoints[name] = {
            "model_state_dict": model.cpu().state_dict(),
            "y_scalers": scalers,
            "target_cols": TARGET_COLS,
            "log_targets": LOG_TARGETS,
            "best_epoch": best_epoch,
            "total_epochs": args.epochs,
            "history": history,
            "dim_pca": dim_pca,
            "passivity_weight": weight,
        }

    metrics = parameter_metrics(test_truth, models, TARGET_COLS)
    passivity = pd.DataFrame(passivity_rows)
    args.output_dir.mkdir(parents=True)
    metrics.to_csv(args.output_dir / "parameter_metrics.csv", index=False)
    passivity.to_csv(args.output_dir / "passivity_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(args.output_dir / "test_predictions.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(
        args.output_dir / "training_history.csv", index=False
    )
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    for name, checkpoint in checkpoints.items():
        torch.save(checkpoint, args.output_dir / f"piae_{name}.pt")

    print("\nMean test MAPE across the five parameters (%)")
    print(metrics.groupby("model", sort=False)["mape_pct"].mean().round(3).to_string())
    print("\nDecoded spectra passivity")
    print(passivity[["model", "violating_sweeps", "violating_sweeps_pct",
                     "violating_frequency_points", "max_excess_above_one"]].to_string(index=False))
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs" / "piae_passivity_ablation")
    parser.add_argument("--epochs", type=int, default=500, help="Epochs for each arm.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--tolerance", type=float, default=1e-6,
                        help="A frequency is flagged when sigma_max exceeds 1 by more than this.")
    args = parser.parse_args()
    if args.epochs < 1 or args.cpu_threads < 1:
        parser.error("--epochs and --cpu-threads must be positive")
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and nonnegative")
    try:
        run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
