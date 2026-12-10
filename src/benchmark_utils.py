"""Shared split validation, metrics and provenance for paired benchmarks."""

import hashlib

import numpy as np
import pandas as pd


def validate_data(x, y, splits):
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("PCA scores and scaled targets must be finite.")
    for split in splits:
        if split.ndim != 1 or split.size == 0 or split.dtype.kind not in "iu":
            raise ValueError("Each split must be a nonempty vector of integer row IDs.")
    pooled = np.concatenate(splits)
    if not np.array_equal(np.sort(pooled), np.arange(len(x))):
        raise ValueError("Train, validation and test splits must partition the PCA rows.")


def parameter_metrics(truth, models, targets):
    if not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Test parameters must be finite and positive to compute MAPE.")
    rows = []
    for name, values in models.items():
        if values.shape != truth.shape or not np.isfinite(values).all():
            raise ValueError(f"{name} produced invalid held-out predictions.")
        absolute_error = np.abs(values - truth)
        relative_error = 100 * absolute_error / np.abs(truth)
        for i, target in enumerate(targets):
            rows.append({
                "model": name,
                "parameter": target,
                "n_test": len(truth),
                "mae": absolute_error[:, i].mean(),
                "mape_pct": relative_error[:, i].mean(),
                "p95_relative_error_pct": np.percentile(relative_error[:, i], 95),
            })
    return pd.DataFrame(rows)


def file_record(path):
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": checksum}
