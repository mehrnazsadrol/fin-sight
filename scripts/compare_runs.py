from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.eval.bootstrap import bootstrap_mean_ci
from src.eval.compare import compare_cells, verdicts_by_question
from src.eval.llm_judge import (
    DEFAULT_COST_CAP_USD,
    JUDGE_MODEL,
    make_judge_client,
    score_file_llm,
)
from src.eval.numeric_scorer import score_file
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

DEFAULT_EVAL_SET = "data/financebench_eval.jsonl"


def parse_run(spec: str) -> tuple[str, Path]:
    name, separator, path = spec.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError(f"--run expects NAME=PATH, got {spec!r}")
    return name, Path(path)


def parse_contrast(spec: str) -> tuple[str, str]:
    treatment, separator, control = spec.partition(":")
    if not separator or not treatment or not control:
        raise argparse.ArgumentTypeError(
            f"--contrast expects TREATMENT:CONTROL, got {spec!r}"
        )
    return treatment, control


def numeric_summary(
    scored: Mapping[str, Any], seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    return {
        "n_numeric_gold": scored["n_numeric_gold"],
        "n_correct": scored["n_correct"],
        "extraction_failure_rate": scored["extraction_failure_rate"],
        "accuracy": bootstrap_mean_ci(
            [float(row["correct"]) for row in scored["per_question"]], seed=seed
        ),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=parse_run, action="append", required=True)
    parser.add_argument("--contrast", type=parse_contrast, action="append", default=[])
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cost-cap", type=float, default=DEFAULT_COST_CAP_USD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    client = make_judge_client(JUDGE_MODEL)
    cells: dict[str, dict[str, str]] = {}
    numeric: dict[str, Any] = {}
    for name, predictions_path in args.run:
        judged = score_file_llm(
            predictions_path,
            args.eval_set,
            output_dir / f"judge_{name}.json",
            client,
            cost_cap_usd=args.cost_cap,
        )
        cells[name] = verdicts_by_question(judged)
        scored = score_file(
            predictions_path,
            args.eval_set,
            output_path=output_dir / f"numeric_{name}.json",
        )
        numeric[name] = numeric_summary(scored, seed=args.seed)
    result = compare_cells(cells, args.contrast, seed=args.seed)
    result["judge_model"] = JUDGE_MODEL
    result["runs"] = {name: str(path) for name, path in args.run}
    result["numeric"] = numeric
    (output_dir / "comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    for name, summary in result["cells"].items():
        logger.info(
            "%s: correct %d/%d | refusals %d",
            name,
            summary["n_correct"],
            summary["n_scored"],
            summary["n_refusal"],
        )
    for label, contrast in result["contrasts"].items():
        logger.info(
            "%s: %+.3f [%.3f, %.3f]",
            label,
            contrast["mean_diff"],
            contrast["ci_low"],
            contrast["ci_high"],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
