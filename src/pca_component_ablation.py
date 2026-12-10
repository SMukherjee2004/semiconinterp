"""Compare 10, 20 and 30 PCA inputs for direct Ra and Ld estimation."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark_utils import file_record, parameter_metrics, validate_data
from cvae_model import AUG_SIGMA, LOG_TARGETS, TARGET_COLS, _load_data
from matched_baseline import (
    BATCH_SIZE,
    GRAD_CLIP,
    LEARNING_RATE,
    MIN_LEARNING_RATE,
    ROOT,
    WEIGHT_DECAY,
    MatchedRegressor,
    predict_physical,
    train,
)

COMPONENT_COUNTS = (10, 20, 30)
INPUT_DIM = max(COMPONENT_COUNTS)
TARGETS = ("Rav", "Ldv")
TARGET_IDX = [TARGET_COLS.index(target) for target in TARGETS]
TARGET_WEIGHTS = (1.0, 1.0)
UNITS = {"Rav": "ohm", "Ldv": "nH"}


class MaskedRegressor(nn.Module):
    """Keep the network size fixed and mask unused normalized scores."""

    def __init__(self, regressor, n_components):
        super().__init__()
        self.regressor = regressor
        self.register_buffer("visible", torch.arange(INPUT_DIM) < n_components)

    def forward(self, x):
        # Mask after training noise is added, so hidden slots stay zero.
        return self.regressor(x.masked_fill(~self.visible, 0.0))


def load_inputs(data_dir):
    pca_dir = data_dir / "pca_artifacts"
    proc_dir = data_dir / "processed"
    splits_dir = data_dir / "splits"
    x10, scaled_targets, scalers, log_idx, train_idx, val_idx, test_idx, dim_pca, archive = (
        _load_data(pca_dir, proc_dir, splits_dir)
    )
    archive.close()
    if dim_pca != COMPONENT_COUNTS[0]:
        raise ValueError("The reference PCA artifact must contain ten components.")
    splits = (train_idx, val_idx, test_idx)
    validate_data(x10, scaled_targets, splits)

    reference_path = proc_dir / "ssec_pca_final_v2.csv"
    extended_path = proc_dir / "ssec_pca_30pc_diag.csv"
    pc_cols = [f"PC{i}" for i in range(1, INPUT_DIM + 1)]
    truth = pd.read_csv(reference_path, usecols=TARGET_COLS)[TARGET_COLS].to_numpy()
    extended = pd.read_csv(extended_path, usecols=pc_cols + TARGET_COLS)
    if not np.array_equal(extended[TARGET_COLS].to_numpy(), truth):
        raise ValueError("The 10-PC and 30-PC files have different labels or row order.")
    if not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Physical targets must be finite and positive.")

    scores = extended[pc_cols].to_numpy(dtype=np.float64)
    score_mean = scores[train_idx].mean(axis=0)
    score_std = scores[train_idx].std(axis=0)
    if not np.isfinite(scores).all() or not np.isfinite(score_std).all() or (score_std <= 0).any():
        raise ValueError("PCA scores must be finite with positive training standard deviations.")
    x = ((scores - score_mean) / score_std).astype(np.float32)
    validate_data(x, scaled_targets, splits)
    # The reference model CSV contains normalized scores. The diagnostic CSV does not.
    x10_from_extended = x[:, :dim_pca]
    if not np.allclose(x10_from_extended, x10, rtol=1e-6, atol=1e-7):
        raise ValueError("The first ten normalized scores differ across the PCA archives.")

    input_paths = [reference_path, extended_path, pca_dir / "pca_score_scaler_params.npz"]
    input_paths.extend(splits_dir / f"split_{s}_idx.npy" for s in ("train", "val", "test"))
    preprocessing = {
        "input_files": {p.name: file_record(p) for p in input_paths},
        "max_abs_difference_in_first_10_scores": float(np.max(np.abs(x10_from_extended - x10))),
        "score_mean": score_mean.tolist(),
        "score_std": score_std.tolist(),
        "target_scaling": {
            target: {
                "mean": float(scalers[target].mean_[0]),
                "scale": float(scalers[target].scale_[0]),
                "log10": target in LOG_TARGETS,
            }
            for target in TARGETS
        },
    }
    return x, scaled_targets, truth, scalers, log_idx, splits, preprocessing


def ra_range_metrics(truth, predictions, train_quartiles):
    test_group = np.searchsorted(train_quartiles, truth[:, 0], side="left")
    rows = []
    for i in range(4):
        mask = test_group == i
        if not mask.any():
            continue
        group_truth = truth[mask, :1]
        group_predictions = {name: values[mask, :1] for name, values in predictions.items()}
        table = parameter_metrics(group_truth, group_predictions, TARGETS[:1])
        table.insert(0, "training_quartile", i + 1)
        table.insert(1, "test_ra_min_ohm", group_truth.min())
        table.insert(2, "test_ra_max_ohm", group_truth.max())
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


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

    scores, scaled, truth, scalers, log_idx, splits, preprocessing = load_inputs(args.data_dir)
    train_idx, val_idx, test_idx = splits
    training = TensorDataset(
        torch.from_numpy(scores[train_idx]), torch.from_numpy(scaled[train_idx][:, TARGET_IDX])
    )
    train_truth = truth[train_idx][:, TARGET_IDX]
    test_truth = truth[test_idx][:, TARGET_IDX]
    train_median = np.median(train_truth, axis=0)
    ra_quartiles = np.quantile(train_truth[:, 0], [0.25, 0.50, 0.75])

    torch.manual_seed(args.seed)
    initial = MatchedRegressor(INPUT_DIM, output_dim=len(TARGETS))
    predictions = {"training_median": np.broadcast_to(train_median, test_truth.shape)}
    histories, checkpoints, runs = [], {}, {}
    print(f"Device: {device} | {len(train_idx)}/{len(val_idx)}/{len(test_idx)} "
          "train/validation/test", flush=True)
    for n_components in COMPONENT_COUNTS:
        name = f"{n_components}pc"
        print(f"\n{name}: first {n_components} of {INPUT_DIM} scores visible", flush=True)
        model = MaskedRegressor(deepcopy(initial), n_components).to(device)
        # The arms share the same initial weights, batch order and training noise.
        torch.manual_seed(args.seed)
        loader = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
        history, best_epoch, best_score = train(
            model, loader, scores[val_idx], truth[val_idx], scalers, log_idx, device,
            args.epochs, target_idx=TARGET_IDX, target_weights=TARGET_WEIGHTS,
        )
        predictions[name] = predict_physical(
            model, scores[test_idx], scalers, log_idx, device, target_idx=TARGET_IDX
        )[:, TARGET_IDX]
        histories.append(pd.DataFrame(history).assign(model=name))
        runs[name] = {"n_components": n_components, "best_epoch": best_epoch,
                      "best_val_smape_pct": best_score}
        checkpoints[name] = model.cpu().state_dict()
        print(f"Best checkpoint: epoch {best_epoch}, val SMAPE {best_score:.3f}%", flush=True)

    metrics = parameter_metrics(test_truth, predictions, TARGETS)
    metrics["mae_unit"] = metrics["parameter"].map(UNITS)
    metrics["r2"] = np.concatenate([
        r2_score(test_truth, values, multioutput="raw_values") for values in predictions.values()
    ])
    ra_metrics = ra_range_metrics(test_truth, predictions, ra_quartiles)
    table = {"sample_idx": np.arange(len(test_idx)), "dataset_row": test_idx}
    for i, target in enumerate(TARGETS):
        table[f"{target}_true"] = test_truth[:, i]
        for name, values in predictions.items():
            table[f"{target}_{name}_pred"] = values[:, i]

    config = {
        **preprocessing,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "seed": args.seed,
        "epochs": args.epochs,
        "cpu_threads": args.cpu_threads,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "min_learning_rate": MIN_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRAD_CLIP,
        "pca_augmentation_std": AUG_SIGMA,
        "input_dim": INPUT_DIM,
        "targets": list(TARGETS),
        "target_weights": list(TARGET_WEIGHTS),
        "checkpoint_metric": "validation SMAPE across Ra and Ld",
        "training_ra_quartiles_ohm": ra_quartiles.tolist(),
        "training_target_medians": dict(zip(TARGETS, train_median.tolist())),
        "runs": runs,
    }
    args.output_dir.mkdir(parents=True)
    metrics.to_csv(args.output_dir / "parameter_metrics.csv", index=False)
    ra_metrics.to_csv(args.output_dir / "ra_by_quartile.csv", index=False)
    pd.DataFrame(table).to_csv(args.output_dir / "test_predictions.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(args.output_dir / "training_history.csv",
                                                 index=False)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    for name, state in checkpoints.items():
        torch.save({"model_state_dict": state, "run": runs[name], "config": config},
                   args.output_dir / f"matched_mlp_{name}.pt")

    print("\nHeld-out parameter metrics")
    print(metrics[["model", "parameter", "mae", "mae_unit", "r2"]].round(4).to_string(index=False))
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs" / "pca_component_ablation")
    parser.add_argument("--epochs", type=int, default=500, help="Epochs per PC count.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.epochs < 1 or args.cpu_threads < 1:
        parser.error("--epochs and --cpu-threads must be positive")
    try:
        run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
