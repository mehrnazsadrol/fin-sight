from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.utils.seed import DEFAULT_SEED

DEFAULT_RESAMPLES = 10_000
DEFAULT_ALPHA = 0.05


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not len(values):
        raise ValueError("bootstrap sample is empty")
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(data), size=(n_resamples, len(data)))
    resampled_means = data[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(resampled_means, [alpha / 2, 1 - alpha / 2])
    return {
        "n": int(len(data)),
        "mean": float(data.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_resamples": n_resamples,
        "alpha": alpha,
        "seed": seed,
    }


def paired_bootstrap_diff_ci(
    treatment: Sequence[float],
    control: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if len(treatment) != len(control):
        raise ValueError(
            f"paired samples differ in length: {len(treatment)} vs {len(control)}"
        )
    if not len(treatment):
        raise ValueError("paired samples are empty")
    diffs = np.asarray(treatment, dtype=float) - np.asarray(control, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    resampled_means = diffs[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(resampled_means, [alpha / 2, 1 - alpha / 2])
    return {
        "n": int(len(diffs)),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_resamples": n_resamples,
        "alpha": alpha,
        "seed": seed,
    }
