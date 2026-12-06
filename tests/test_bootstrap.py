from __future__ import annotations

import pytest

from src.eval.bootstrap import bootstrap_mean_ci, paired_bootstrap_diff_ci


def test_identical_samples_give_zero_diff_and_degenerate_ci():
    result = paired_bootstrap_diff_ci([1, 0, 1, 0], [1, 0, 1, 0])
    assert result["mean_diff"] == 0.0
    assert result["ci_low"] == 0.0
    assert result["ci_high"] == 0.0
    assert result["n"] == 4


def test_constant_improvement_gives_degenerate_positive_ci():
    result = paired_bootstrap_diff_ci([1, 1, 1, 1], [0, 0, 0, 0])
    assert result["mean_diff"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0


def test_ci_brackets_mean_and_is_deterministic():
    treatment = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    control = [1, 0, 0, 0, 1, 0, 0, 1, 0, 0]
    first = paired_bootstrap_diff_ci(treatment, control, seed=42)
    second = paired_bootstrap_diff_ci(treatment, control, seed=42)
    assert first == second
    assert first["ci_low"] <= first["mean_diff"] <= first["ci_high"]
    assert first["mean_diff"] == pytest.approx(0.4)
    assert first["ci_low"] > 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci([1, 0], [1])


def test_empty_samples_raise():
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci([], [])


def test_mean_ci_constant_sample_is_degenerate():
    result = bootstrap_mean_ci([1, 1, 1])
    assert result["mean"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0
    assert result["n"] == 3


def test_mean_ci_brackets_mean_and_is_deterministic():
    values = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0] * 10
    first = bootstrap_mean_ci(values, seed=7)
    assert first == bootstrap_mean_ci(values, seed=7)
    assert first["mean"] == pytest.approx(0.5)
    assert first["ci_low"] < 0.5 < first["ci_high"]


def test_mean_ci_empty_raises():
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])
