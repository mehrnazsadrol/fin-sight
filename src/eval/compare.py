from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.eval.bootstrap import (
    DEFAULT_ALPHA,
    bootstrap_mean_ci,
    paired_bootstrap_diff_ci,
)
from src.utils.seed import DEFAULT_SEED

CORRECT = "correct"
REFUSAL = "refusal"
ERROR = "error"


def verdicts_by_question(judge_result: Mapping[str, Any]) -> dict[str, str]:
    return {
        record["question_id"]: record["verdict"]
        for record in judge_result["per_question"]
    }


def cell_summary(
    verdicts: Mapping[str, str],
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    scored = [verdict for verdict in verdicts.values() if verdict != ERROR]
    if not scored:
        raise ValueError("cell has no scored verdicts")
    answered = [verdict for verdict in scored if verdict != REFUSAL]
    return {
        "n_scored": len(scored),
        "n_error": len(verdicts) - len(scored),
        "n_correct": scored.count(CORRECT),
        "n_refusal": scored.count(REFUSAL),
        "n_answered": len(answered),
        "accuracy": bootstrap_mean_ci(
            [float(verdict == CORRECT) for verdict in scored], alpha=alpha, seed=seed
        ),
        "refusal_rate": bootstrap_mean_ci(
            [float(verdict == REFUSAL) for verdict in scored], alpha=alpha, seed=seed
        ),
        "accuracy_when_answering": (
            bootstrap_mean_ci(
                [float(verdict == CORRECT) for verdict in answered],
                alpha=alpha,
                seed=seed,
            )
            if answered
            else None
        ),
    }


def paired_contrast(
    treatment: Mapping[str, str],
    control: Mapping[str, str],
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    question_ids = sorted(
        question_id
        for question_id in treatment.keys() & control.keys()
        if ERROR not in (treatment[question_id], control[question_id])
    )
    result = paired_bootstrap_diff_ci(
        [float(treatment[question_id] == CORRECT) for question_id in question_ids],
        [float(control[question_id] == CORRECT) for question_id in question_ids],
        alpha=alpha,
        seed=seed,
    )
    result["excludes_zero"] = result["ci_low"] > 0 or result["ci_high"] < 0
    return result


def compare_cells(
    cells: Mapping[str, Mapping[str, str]],
    contrasts: Sequence[tuple[str, str]],
    family_alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    missing = sorted({name for pair in contrasts for name in pair} - cells.keys())
    if missing:
        raise ValueError(f"contrasts reference unknown cells: {missing}")
    contrast_alpha = family_alpha / len(contrasts) if contrasts else family_alpha
    return {
        "family_alpha": family_alpha,
        "contrast_alpha": contrast_alpha,
        "cells": {
            name: cell_summary(verdicts, seed=seed) for name, verdicts in cells.items()
        },
        "contrasts": {
            f"{treatment} - {control}": paired_contrast(
                cells[treatment], cells[control], alpha=contrast_alpha, seed=seed
            )
            for treatment, control in contrasts
        },
    }
