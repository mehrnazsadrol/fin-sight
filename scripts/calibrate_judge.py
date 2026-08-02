from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.eval.llm_judge import (
    DEFAULT_COST_CAP_USD,
    ERROR_VERDICT,
    JUDGE_MODEL,
    VERDICTS,
    JudgeClient,
    judge_many,
    make_judge_client,
)
from src.eval.numeric_scorer import extract_numbers, numeric_match
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

RESULTS_COMMIT_SHA = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
RESULTS_BASE_URL = (
    "https://raw.githubusercontent.com/patronus-ai/financebench/"
    f"{RESULTS_COMMIT_SHA}/results"
)
RESULT_FILES = (
    "claude-2_inContext.jsonl",
    "claude-2_inContext_reverse.jsonl",
    "gpt-4-1106-preview_closedBook.jsonl",
    "gpt-4-1106-preview_inContext.jsonl",
    "gpt-4-1106-preview_inContext_reverse.jsonl",
    "gpt-4-1106-preview_oracle.jsonl",
    "gpt-4-1106-preview_oracle_reverse.jsonl",
    "gpt-4-1106-preview_sharedStore.jsonl",
    "gpt-4-1106-preview_singleStore.jsonl",
    "gpt-4_closedBook.jsonl",
    "gpt-4_oracle.jsonl",
    "gpt-4_oracle_reverse.jsonl",
    "gpt-4_sharedStore.jsonl",
    "gpt-4_singleStore.jsonl",
    "llama2_sharedStore.jsonl",
    "llama2_singleStore.jsonl",
)
LABEL_MAP = {
    "Correct Answer": "correct",
    "Incorrect Answer": "incorrect",
    "Refusal": "refusal",
}
DEFAULT_CACHE_DIR = "results/judge_calibration"
DEFAULT_LIMIT = 600
BOOTSTRAP_ITERATIONS = 2000
TRANSFER_CAVEAT = (
    "FinanceBench's human annotations grade GPT-4-class and Llama-2 outputs; "
    "FinSight's model under test is a 3.8B Phi-3 with different failure "
    "modes, so judge-human agreement measured here may not transfer exactly."
)


def download_results(cache_dir: str | Path) -> list[Path]:
    import requests

    directory = Path(cache_dir) / "raw"
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in RESULT_FILES:
        path = directory / name
        if not path.exists():
            logger.info("Downloading %s", name)
            response = requests.get(f"{RESULTS_BASE_URL}/{name}", timeout=60)
            response.raise_for_status()
            temp_path = path.with_suffix(".tmp")
            temp_path.write_bytes(response.content)
            temp_path.replace(path)
        paths.append(path)
    return paths


def load_annotated_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        with path.open() as handle:
            for line in handle:
                raw = json.loads(line)
                label = LABEL_MAP.get(raw["label"])
                if label is None:
                    continue
                records.append(
                    {
                        "financebench_id": raw["financebench_id"],
                        "model_name": raw["model_name"],
                        "eval_mode": raw["eval_mode"],
                        "question": raw["question"],
                        "gold_answer": str(raw["gold_answer"]),
                        "model_answer": str(raw["model_answer"] or ""),
                        "human_label": label,
                    }
                )
    return records


def sample_records(
    records: Sequence[Mapping[str, Any]], limit: int, seed: int
) -> list[Mapping[str, Any]]:
    if limit >= len(records):
        return list(records)
    rng = random.Random(seed)
    return rng.sample(list(records), limit)


def cohens_kappa(pairs: Sequence[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    observed = sum(1 for judge, human in pairs if judge == human) / n
    classes = set(label for pair in pairs for label in pair)
    expected = 0.0
    for label in classes:
        judge_marginal = sum(1 for judge, _ in pairs if judge == label) / n
        human_marginal = sum(1 for _, human in pairs if human == label) / n
        expected += judge_marginal * human_marginal
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def bootstrap_kappa_ci(
    pairs: Sequence[tuple[str, str]],
    seed: int,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> tuple[float, float]:
    rng = random.Random(seed)
    samples = []
    pair_list = list(pairs)
    for _ in range(iterations):
        resample = [rng.choice(pair_list) for _ in pair_list]
        samples.append(cohens_kappa(resample))
    samples.sort()
    lower = samples[int(0.025 * iterations)]
    upper = samples[int(0.975 * iterations) - 1]
    return lower, upper


def confusion_matrix(pairs: Sequence[tuple[str, str]]) -> dict[str, dict[str, int]]:
    matrix = {human: {judge: 0 for judge in VERDICTS} for human in VERDICTS}
    for judge, human in pairs:
        matrix[human][judge] += 1
    return matrix


def pearson_binary(xs: Sequence[int], ys: Sequence[int]) -> float | None:
    n = len(xs)
    if n == 0:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return covariance / math.sqrt(var_x * var_y)


def judge_vs_numeric_correlation(
    sampled: Sequence[Mapping[str, Any]],
    judged: Sequence[Mapping[str, Any]],
    eval_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    judge_scores = []
    numeric_scores = []
    for record, verdict in zip(sampled, judged):
        if verdict["verdict"] == ERROR_VERDICT:
            continue
        eval_item = eval_by_id.get(record["financebench_id"])
        if eval_item is None or eval_item["answer_type"] != "numeric":
            continue
        if eval_item["gold_answer_numeric"] is None:
            continue
        candidates = extract_numbers(record["model_answer"])
        numeric_correct = bool(candidates) and numeric_match(
            candidates,
            eval_item["gold_answer_numeric"],
            eval_item["gold_answer_text"],
        )
        judge_scores.append(1 if verdict["verdict"] == "correct" else 0)
        numeric_scores.append(1 if numeric_correct else 0)
    return {
        "n": len(judge_scores),
        "pearson_r": pearson_binary(judge_scores, numeric_scores),
    }


def calibrate(
    client: JudgeClient,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    eval_set_path: str | Path = "data/financebench_eval.jsonl",
    limit: int = DEFAULT_LIMIT,
    seed: int = DEFAULT_SEED,
    cost_cap_usd: float = DEFAULT_COST_CAP_USD,
    model: str = JUDGE_MODEL,
) -> dict[str, Any]:
    paths = download_results(cache_dir)
    records = load_annotated_records(paths)
    sampled = sample_records(records, limit, seed)
    with Path(eval_set_path).open() as handle:
        eval_by_id = {
            item["question_id"]: item for item in (json.loads(line) for line in handle)
        }
    tasks = [
        {
            "question": record["question"],
            "gold_answer": record["gold_answer"],
            "model_answer": record["model_answer"],
        }
        for record in sampled
    ]
    judged = judge_many(
        client,
        tasks,
        Path(cache_dir) / "verdict_cache.jsonl",
        cost_cap_usd=cost_cap_usd,
        model=model,
    )
    pairs = [
        (verdict["verdict"], record["human_label"])
        for record, verdict in zip(sampled, judged)
        if verdict["verdict"] != ERROR_VERDICT
    ]
    n_error = len(judged) - len(pairs)
    kappa = cohens_kappa(pairs)
    kappa_low, kappa_high = bootstrap_kappa_ci(pairs, seed)
    prevalence = {
        label: sum(1 for _, human in pairs if human == label) / len(pairs)
        for label in VERDICTS
    }
    report = {
        "n_annotated_total": len(records),
        "n_sampled": len(sampled),
        "n_judged": len(pairs),
        "n_error": n_error,
        "sampling": {"method": "seeded simple random", "seed": seed},
        "raw_agreement": (
            sum(1 for judge, human in pairs if judge == human) / len(pairs)
            if pairs
            else 0.0
        ),
        "cohens_kappa": kappa,
        "cohens_kappa_ci95": [kappa_low, kappa_high],
        "confusion_matrix_human_rows_judge_cols": confusion_matrix(pairs),
        "human_label_prevalence": prevalence,
        "judge_vs_numeric": judge_vs_numeric_correlation(sampled, judged, eval_by_id),
        "judge_model": model,
        "results_commit": RESULTS_COMMIT_SHA,
        "transfer_caveat": TRANSFER_CAVEAT,
    }
    output_path = Path(cache_dir) / "calibration_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--eval-set", default="data/financebench_eval.jsonl")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--max-cost", type=float, default=DEFAULT_COST_CAP_USD)
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    report = calibrate(
        make_judge_client(args.model),
        cache_dir=args.cache_dir,
        eval_set_path=args.eval_set,
        limit=args.limit,
        seed=args.seed,
        cost_cap_usd=args.max_cost,
        model=args.model,
    )
    logger.info(
        "kappa=%.3f [%.3f, %.3f] raw_agreement=%.3f n=%d pearson(judge,numeric)=%s",
        report["cohens_kappa"],
        report["cohens_kappa_ci95"][0],
        report["cohens_kappa_ci95"][1],
        report["raw_agreement"],
        report["n_judged"],
        report["judge_vs_numeric"]["pearson_r"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
