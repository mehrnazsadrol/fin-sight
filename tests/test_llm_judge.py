from __future__ import annotations

import json

import pytest

from scripts.calibrate_judge import (
    LABEL_MAP,
    bootstrap_kappa_ci,
    cohens_kappa,
    confusion_matrix,
    judge_vs_numeric_correlation,
    load_annotated_records,
    pearson_binary,
    sample_records,
)
from src.eval.llm_judge import (
    ERROR_VERDICT,
    FALLBACK_JUDGE_MODEL,
    JUDGE_MODEL,
    CostCapExceededError,
    GeminiJudgeClient,
    JudgeError,
    OpenAIJudgeClient,
    build_judge_messages,
    estimate_batch_cost_usd,
    extract_gemini_text,
    judge_answer,
    judge_many,
    make_judge_client,
    parse_judge_response,
    prompt_hash,
    score_file_llm,
    summarize_verdicts,
)


class FakeJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def complete(self, messages: list[dict]) -> str:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if response == "RAISE":
            raise RuntimeError("api down")
        return response


def verdict_json(verdict: str, faithful: bool | None = None) -> str:
    return json.dumps(
        {"verdict": verdict, "faithful": faithful, "reasoning": "because"}
    )


def test_build_judge_messages_evidence_optional() -> None:
    with_evidence = build_judge_messages("q", "gold", "answer", "evidence")
    without = build_judge_messages("q", "gold", "answer")
    assert "SOURCE EVIDENCE" in with_evidence[1]["content"]
    assert "SOURCE EVIDENCE" not in without[1]["content"]
    assert with_evidence[0]["content"] == without[0]["content"]


def test_parse_judge_response_verdicts() -> None:
    parsed = parse_judge_response(verdict_json("correct", True), expect_faithful=True)
    assert parsed["verdict"] == "correct" and parsed["faithful"] is True
    parsed = parse_judge_response(verdict_json("refusal", True), expect_faithful=False)
    assert parsed["faithful"] is None
    with pytest.raises(ValueError):
        parse_judge_response(verdict_json("maybe"), expect_faithful=False)
    with pytest.raises(ValueError):
        parse_judge_response(verdict_json("correct", None), expect_faithful=True)


def test_judge_answer_retries_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr("src.eval.llm_judge.time.sleep", lambda _: None)
    client = FakeJudgeClient(["RAISE", verdict_json("correct")])
    result = judge_answer(client, "q", "gold", "answer")
    assert result["verdict"] == "correct"
    assert client.calls == 2


def test_judge_answer_error_after_retries(monkeypatch) -> None:
    monkeypatch.setattr("src.eval.llm_judge.time.sleep", lambda _: None)
    client = FakeJudgeClient(["RAISE"])
    result = judge_answer(client, "q", "gold", "answer")
    assert result["verdict"] == ERROR_VERDICT
    assert client.calls == 3


def make_tasks(n: int) -> list[dict]:
    return [
        {
            "question": f"question {i}",
            "gold_answer": f"gold {i}",
            "model_answer": f"answer {i}",
        }
        for i in range(n)
    ]


def test_judge_many_uses_cache(tmp_path) -> None:
    cache_path = tmp_path / "cache.jsonl"
    tasks = make_tasks(3)
    client = FakeJudgeClient([verdict_json("correct")])
    first = judge_many(client, tasks, cache_path)
    assert client.calls == 3
    client_second = FakeJudgeClient([verdict_json("incorrect")])
    second = judge_many(client_second, tasks, cache_path)
    assert client_second.calls == 0
    assert [r["verdict"] for r in second] == [r["verdict"] for r in first]


def test_judge_many_does_not_cache_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("src.eval.llm_judge.time.sleep", lambda _: None)
    cache_path = tmp_path / "cache.jsonl"
    client = FakeJudgeClient(["RAISE"])
    results = judge_many(client, make_tasks(1), cache_path)
    assert results[0]["verdict"] == ERROR_VERDICT
    assert not cache_path.exists()


def test_judge_many_cost_guardrail_raises(tmp_path) -> None:
    huge_tasks = [
        {
            "question": "q " * 200_000,
            "gold_answer": "gold",
            "model_answer": "answer",
        }
        for _ in range(10)
    ]
    client = FakeJudgeClient([verdict_json("correct")])
    with pytest.raises(CostCapExceededError):
        judge_many(
            client,
            huge_tasks,
            tmp_path / "cache.jsonl",
            model=FALLBACK_JUDGE_MODEL,
        )
    assert client.calls == 0


def test_estimate_batch_cost_free_for_gemini() -> None:
    messages = [build_judge_messages("q " * 1000, "gold", "answer")]
    assert estimate_batch_cost_usd(messages, model=JUDGE_MODEL) == 0.0
    assert estimate_batch_cost_usd(messages, model=FALLBACK_JUDGE_MODEL) > 0.0
    unknown = estimate_batch_cost_usd(messages, model="mystery-model")
    assert unknown >= estimate_batch_cost_usd(messages, model=FALLBACK_JUDGE_MODEL)


def test_extract_gemini_text() -> None:
    payload = {
        "candidates": [{"content": {"parts": [{"text": verdict_json("correct")}]}}]
    }
    assert extract_gemini_text(payload) == verdict_json("correct")
    with pytest.raises(JudgeError):
        extract_gemini_text({"candidates": []})
    with pytest.raises(JudgeError):
        extract_gemini_text({"candidates": [{"content": {"parts": []}}]})


def test_make_judge_client_routing(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert isinstance(make_judge_client(JUDGE_MODEL), GeminiJudgeClient)
    assert isinstance(make_judge_client(FALLBACK_JUDGE_MODEL), OpenAIJudgeClient)


def test_gemini_client_requires_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(KeyError):
        GeminiJudgeClient()


def test_prompt_hash_stable_and_distinct() -> None:
    messages_a = build_judge_messages("q", "gold", "a")
    messages_b = build_judge_messages("q", "gold", "b")
    assert prompt_hash("m", messages_a) == prompt_hash("m", messages_a)
    assert prompt_hash("m", messages_a) != prompt_hash("m", messages_b)
    assert prompt_hash("m", messages_a) != prompt_hash("other", messages_a)


def make_eval_item(question_id: str, answer_type: str = "numeric") -> dict:
    return {
        "question_id": question_id,
        "question": f"question {question_id}",
        "gold_answer_text": "1,577",
        "gold_answer_numeric": 1577.0,
        "answer_type": answer_type,
        "evidence_text": "capex was 1,577 in FY2018",
    }


def test_score_file_llm_ten_example_fixture(tmp_path) -> None:
    predictions_path = tmp_path / "raw_predictions.jsonl"
    eval_set_path = tmp_path / "eval.jsonl"
    output_path = tmp_path / "judge_scores.json"
    answer_types = (
        ["numeric"] * 4 + ["narrative"] * 3 + ["boolean"] * 2 + ["categorical"]
    )
    with eval_set_path.open("w") as handle:
        for i, answer_type in enumerate(answer_types):
            handle.write(json.dumps(make_eval_item(f"q{i}", answer_type)) + "\n")
    with predictions_path.open("w") as handle:
        for i in range(10):
            handle.write(
                json.dumps({"id": f"q{i}", "prediction": f"answer {i}"}) + "\n"
            )
    responses = (
        [verdict_json("correct", True)] * 6
        + [verdict_json("incorrect", False)] * 2
        + [verdict_json("refusal", True)] * 2
    )

    class SequencedClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages: list[dict]) -> str:
            response = responses[self.calls]
            self.calls += 1
            return response

    result = score_file_llm(
        predictions_path,
        eval_set_path,
        output_path,
        SequencedClient(),
        cache_path=tmp_path / "cache.jsonl",
    )
    summary = result["summary"]
    assert summary["n_total"] == 10
    assert summary["n_error"] == 0
    assert summary["n_correct"] == 6
    assert summary["n_refusal"] == 2
    assert summary["refusal_rate"] == pytest.approx(0.2)
    assert set(summary["per_answer_type"]) == {
        "numeric",
        "narrative",
        "boolean",
        "categorical",
    }
    assert len(result["per_question"]) == 10
    saved = json.loads(output_path.read_text())
    assert saved["summary"]["n_correct"] == 6


def test_summarize_verdicts_excludes_errors() -> None:
    records = [
        {"question_id": "a", "answer_type": "numeric", "verdict": "correct"},
        {"question_id": "b", "answer_type": "numeric", "verdict": ERROR_VERDICT},
    ]
    summary = summarize_verdicts(records)
    assert summary["n_total"] == 2
    assert summary["n_scored"] == 1
    assert summary["n_error"] == 1
    assert summary["correct_rate"] == 1.0


def test_label_map_covers_financebench_labels() -> None:
    assert LABEL_MAP == {
        "Correct Answer": "correct",
        "Incorrect Answer": "incorrect",
        "Refusal": "refusal",
    }


def test_load_annotated_records(tmp_path) -> None:
    path = tmp_path / "gpt-4_oracle.jsonl"
    rows = [
        {
            "financebench_id": "financebench_id_1",
            "model_name": "gpt-4",
            "eval_mode": "oracle",
            "question": "q",
            "gold_answer": 1577,
            "model_answer": "The answer is 1,577.",
            "label": "Correct Answer",
        },
        {
            "financebench_id": "financebench_id_2",
            "model_name": "gpt-4",
            "eval_mode": "oracle",
            "question": "q2",
            "gold_answer": "yes",
            "model_answer": None,
            "label": "Refusal",
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    records = load_annotated_records([path])
    assert len(records) == 2
    assert records[0]["human_label"] == "correct"
    assert records[0]["gold_answer"] == "1577"
    assert records[1]["human_label"] == "refusal"
    assert records[1]["model_answer"] == ""


def test_sample_records_seeded_and_bounded() -> None:
    records = [{"i": i} for i in range(100)]
    first = sample_records(records, 10, seed=7)
    second = sample_records(records, 10, seed=7)
    assert first == second
    assert len(first) == 10
    assert sample_records(records, 200, seed=7) == records


def test_cohens_kappa_bounds() -> None:
    perfect = [("correct", "correct")] * 50 + [("refusal", "refusal")] * 10
    assert cohens_kappa(perfect) == 1.0
    disagree = [("correct", "incorrect"), ("incorrect", "correct")]
    assert cohens_kappa(disagree) < 0
    assert cohens_kappa([]) == 0.0


def test_bootstrap_kappa_ci_contains_point_estimate() -> None:
    pairs = [("correct", "correct")] * 40 + [("incorrect", "correct")] * 10
    kappa = cohens_kappa(pairs)
    low, high = bootstrap_kappa_ci(pairs, seed=3, iterations=200)
    assert low <= kappa <= high or (low == high == 0.0)


def test_confusion_matrix_rows_are_human() -> None:
    pairs = [("correct", "incorrect"), ("correct", "incorrect")]
    matrix = confusion_matrix(pairs)
    assert matrix["incorrect"]["correct"] == 2
    assert matrix["correct"]["correct"] == 0


def test_pearson_binary() -> None:
    assert pearson_binary([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert pearson_binary([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert pearson_binary([1, 1, 1], [1, 0, 1]) is None
    assert pearson_binary([], []) is None


def test_judge_vs_numeric_correlation() -> None:
    sampled = [
        {"financebench_id": "q0", "model_answer": "The value is 1,577."},
        {"financebench_id": "q1", "model_answer": "The value is 9,999."},
        {"financebench_id": "q2", "model_answer": "narrative text"},
    ]
    judged = [
        {"verdict": "correct"},
        {"verdict": "incorrect"},
        {"verdict": "correct"},
    ]
    eval_by_id = {
        "q0": make_eval_item("q0"),
        "q1": make_eval_item("q1"),
        "q2": make_eval_item("q2", answer_type="narrative"),
    }
    result = judge_vs_numeric_correlation(sampled, judged, eval_by_id)
    assert result["n"] == 2
    assert result["pearson_r"] == pytest.approx(1.0)
