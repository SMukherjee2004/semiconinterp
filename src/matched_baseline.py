"""Train a deterministic control for the CVAE on the archived PCA split."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark_utils import file_record, parameter_metrics, validate_data
from cvae_model import (
    AUG_SIGMA,
    LOG_TARGETS,
    OBS_IDX,
    PHYS_WEIGHTS,
    TARGET_COLS,
    CVAEEncoder,
    _augment_pca_scores,
    _inverse,
    _load_data,
    _smape_obs,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs" / "csv"
TARGETS = [TARGET_COLS[i] for i in OBS_IDX]
TARGET_WEIGHTS = [PHYS_WEIGHTS[i] for i in OBS_IDX]
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MIN_LEARNING_RATE = 1e-5
GRAD_CLIP = 1.0


class MatchedRegressor(nn.Module):
    def __init__(self, input_dim, output_dim=len(TARGETS)):
        super().__init__()
        encoder = CVAEEncoder(input_dim, latent_dim=output_dim)
        self.shared = encoder.shared
        self.point_head = encoder.fc_mu

    def forward(self, x):
        return self.point_head(self.shared(x))


def archived_predictions(path, dataset_rows, truth):
    table = pd.read_csv(path)
    labels = [f"{target}_true" for target in TARGETS]
    predictions = [f"{target}_pred" for target in TARGETS]
    missing = set(labels + predictions + ["sample_idx"]) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")

    if len(table) != len(dataset_rows):
        raise ValueError(f"{path} does not cover the current held-out split.")
    if not np.array_equal(table["sample_idx"].to_numpy(), np.arange(len(dataset_rows))):
        raise ValueError(f"{path} must have one row per test position in split order.")
    if "dataset_row" in table and not np.array_equal(table["dataset_row"], dataset_rows):
        raise ValueError(f"{path} has different dataset row IDs from the test split.")

    saved_truth = table[labels].to_numpy(dtype=np.float64)
    # The two original exporters reverse different float32 target scalers.
    if not np.allclose(saved_truth, truth, rtol=2e-6, atol=1e-6):
        raise ValueError(
            f"{path} has labels that do not match the current test split. "
            "Supply a prediction CSV exported on these PCA data and split files."
        )
    values = table[predictions].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite predictions.")
    return values


@torch.inference_mode()
def predict_physical(model, scores, scalers, log_idx, device, *, target_idx=OBS_IDX):
    model.eval()
    scaled = torch.cat([
        model(batch.to(device)).cpu()
        for batch in torch.from_numpy(scores).split(BATCH_SIZE)
    ]).numpy()
    # The CVAE inverse transform expects six columns.
    full_shape = np.zeros((len(scaled), len(TARGET_COLS)), dtype=scaled.dtype)
    full_shape[:, target_idx] = scaled
    return _inverse(full_shape, scalers, log_idx)


def train(model, loader, val_scores, val_truth, scalers, log_idx, device, epochs, *,
          target_idx=OBS_IDX, target_weights=TARGET_WEIGHTS):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE
    )
    weights = torch.tensor(target_weights, device=device)
    best_score, best_epoch, best_state = float("inf"), 0, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for scores, labels in loader:
            scores, labels = scores.to(device), labels.to(device)
            optimizer.zero_grad()
            prediction = model(_augment_pca_scores(scores))
            loss = (weights * (prediction - labels).square()).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            loss_sum += loss.item() * len(scores)

        val_pred = predict_physical(
            model, val_scores, scalers, log_idx, device, target_idx=target_idx
        )
        val_smape = float(_smape_obs(val_pred, val_truth, target_idx))
        train_loss = loss_sum / len(loader.dataset)
        if not np.isfinite([train_loss, val_smape]).all():
            raise ValueError(f"Non-finite loss or validation SMAPE at epoch {epoch}.")
        history.append({
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_weighted_mse": train_loss,
            "val_smape_pct": val_smape,
        })
        if val_smape < best_score:
            best_score, best_epoch = val_smape, epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        scheduler.step()
        if epoch in (1, epochs) or epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | MSE {train_loss:.6f} | val SMAPE {val_smape:.3f}%",
                  flush=True)

    model.load_state_dict(best_state)
    return history, best_epoch, best_score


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
    x, y, scalers, log_idx, train_idx, val_idx, test_idx, dim_pca, _ = _load_data(
        pca_dir, proc_dir, splits_dir
    )
    validate_data(x, y, (train_idx, val_idx, test_idx))
    test_truth = _inverse(y[test_idx], scalers, log_idx)[:, OBS_IDX]
    if not np.isfinite(test_truth).all() or (test_truth <= 0).any():
        raise ValueError("Test parameters must be finite and positive to compute MAPE.")
    models = {
        "PIAE": archived_predictions(args.piae_predictions, test_idx, test_truth),
        "CVAE": archived_predictions(args.cvae_predictions, test_idx, test_truth),
    }
    metadata = {
        "input_files": {
            label: file_record(path) for label, path in {
                "pca_scores": proc_dir / "ssec_pca_final_v2.csv",
                "pca_score_scaler": pca_dir / "pca_score_scaler_params.npz",
                "train_split": splits_dir / "split_train_idx.npy",
                "validation_split": splits_dir / "split_val_idx.npy",
                "test_split": splits_dir / "split_test_idx.npy",
                "piae_predictions": args.piae_predictions,
                "cvae_predictions": args.cvae_predictions,
            }.items()
        },
        "device": str(device),
        "torch_version": str(torch.__version__),
        "seed": args.seed,
        "epochs": args.epochs,
        "cpu_threads": args.cpu_threads,
        "input_dim": dim_pca,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "min_learning_rate": MIN_LEARNING_RATE,
        "gradient_clip": GRAD_CLIP,
        "augmentation_std": AUG_SIGMA,
        "targets": TARGETS,
        "target_weights": TARGET_WEIGHTS,
        "target_scaling": {
            name: {
                "mean": float(scalers[name].mean_[0]),
                "scale": float(scalers[name].scale_[0]),
                "log10": name in LOG_TARGETS,
            }
            for name in TARGETS
        },
    }
    print(f"Device: {device} | {dim_pca} PCs | "
          f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)} train/validation/test",
          flush=True)

    training = TensorDataset(torch.from_numpy(x[train_idx]),
                             torch.from_numpy(y[train_idx][:, OBS_IDX]))
    loader = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    model = MatchedRegressor(dim_pca).to(device)
    val_truth = _inverse(y[val_idx], scalers, log_idx)
    history, best_epoch, best_score = train(
        model, loader, x[val_idx], val_truth, scalers, log_idx, device, args.epochs
    )
    models["Matched MLP"] = predict_physical(
        model, x[test_idx], scalers, log_idx, device
    )[:, OBS_IDX]
    metrics = parameter_metrics(test_truth, models, TARGETS)
    predictions = {"sample_idx": np.arange(len(test_idx)), "dataset_row": test_idx}
    for i, name in enumerate(TARGETS):
        predictions[f"{name}_true"] = test_truth[:, i]
        for tag, model_name in (("piae", "PIAE"), ("cvae", "CVAE"), ("matched_mlp", "Matched MLP")):
            predictions[f"{name}_{tag}_pred"] = models[model_name][:, i]

    metadata.update(best_epoch=best_epoch, best_val_smape_pct=best_score)
    args.output_dir.mkdir(parents=True)
    metrics.to_csv(args.output_dir / "comparison_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(args.output_dir / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(args.output_dir / "training_history.csv", index=False)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    torch.save({"model_state_dict": model.cpu().state_dict(), "config": metadata},
               args.output_dir / "matched_mlp.pt")
    print(f"Best checkpoint: epoch {best_epoch}, val SMAPE {best_score:.3f}%")
    print("Mean test MAPE across the five shared parameters (%)")
    print(metrics.groupby("model", sort=False)["mape_pct"].mean().round(3).to_string())
    print(f"Results written to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--piae-predictions", type=Path,
                        default=ARCHIVE / "piae" / "piae_parity_test.csv")
    parser.add_argument("--cvae-predictions", type=Path,
                        default=ARCHIVE / "cvae" / "cvae_parity_test.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "matched_baseline")
    parser.add_argument("--epochs", type=int, default=500)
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
