from __future__ import annotations

import pytest

from src.eval.compare import (
    cell_summary,
    compare_cells,
    paired_contrast,
    verdicts_by_question,
)

BASE = {"q1": "correct", "q2": "refusal", "q3": "incorrect", "q4": "refusal"}
FINETUNED = {"q1": "correct", "q2": "incorrect", "q3": "correct", "q4": "error"}


def test_verdicts_by_question_reads_judge_output():
    judge = {
        "per_question": [
            {"question_id": "q1", "verdict": "correct", "faithful": True},
            {"question_id": "q2", "verdict": "refusal", "faithful": True},
        ]
    }
    assert verdicts_by_question(judge) == {"q1": "correct", "q2": "refusal"}


def test_cell_summary_separates_refusals_from_answered_accuracy():
    summary = cell_summary(BASE)
    assert summary["n_scored"] == 4
    assert summary["n_correct"] == 1
    assert summary["n_refusal"] == 2
    assert summary["n_answered"] == 2
    assert summary["accuracy"]["mean"] == pytest.approx(0.25)
    assert summary["refusal_rate"]["mean"] == pytest.approx(0.5)
    assert summary["accuracy_when_answering"]["mean"] == pytest.approx(0.5)


def test_cell_summary_excludes_errors_and_handles_all_refusals():
    summary = cell_summary({"q1": "refusal", "q2": "error"})
    assert summary["n_scored"] == 1
    assert summary["n_error"] == 1
    assert summary["accuracy_when_answering"] is None
    with pytest.raises(ValueError):
        cell_summary({"q1": "error"})


def test_paired_contrast_drops_questions_with_an_error_in_either_cell():
    result = paired_contrast(FINETUNED, BASE)
    assert result["n"] == 3
    assert result["mean_diff"] == pytest.approx(1 / 3)


def test_compare_cells_applies_bonferroni_to_contrasts():
    result = compare_cells(
        {"ft": FINETUNED, "base": BASE},
        [("ft", "base"), ("base", "ft")],
        family_alpha=0.05,
    )
    assert result["contrast_alpha"] == pytest.approx(0.025)
    assert result["contrasts"]["ft - base"]["alpha"] == pytest.approx(0.025)
    assert result["cells"]["base"]["accuracy"]["alpha"] == pytest.approx(0.05)
    assert set(result["contrasts"]) == {"ft - base", "base - ft"}


def test_compare_cells_rejects_unknown_cells():
    with pytest.raises(ValueError, match="unknown"):
        compare_cells({"ft": FINETUNED}, [("ft", "base")])
