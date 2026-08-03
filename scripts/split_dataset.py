from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from scripts.check_contamination import find_question_overlap
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

INPUT_PATH = "data/raft_train.jsonl"
CLEAN_PATH = "data/finqa_train_clean.jsonl"
TRAIN_OUTPUT_PATH = "data/raft_train_final.jsonl"
VAL_OUTPUT_PATH = "data/raft_val.jsonl"
STATS_PATH = "data/split_stats.json"
FINANCEBENCH_PATH = "data/financebench_eval.jsonl"

VAL_FRACTION = 0.05
HAS_GOLD_TOLERANCE = 0.03
MIN_PER_STRATUM = 1

ID_PATTERN = re.compile(r"^(.+)-\d+$")


def page_group(record_id: str) -> str:
    match = ID_PATTERN.match(record_id)
    if match is None:
        raise ValueError(f"Record id does not match '<page>-<n>': {record_id!r}")
    return match.group(1)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def load_questions_by_id(path: str | Path) -> dict[str, str]:
    return {record["id"]: str(record["question"]) for record in load_records(path)}


def as_question_records(
    split: Sequence[Mapping[str, Any]],
    questions_by_id: Mapping[str, str],
) -> list[dict[str, str]]:
    return [
        {"id": record["id"], "question": questions_by_id[record["id"]]}
        for record in split
        if record["id"] in questions_by_id
    ]


def split_records(
    records: Sequence[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
    val_fraction: float = VAL_FRACTION,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0.0 < val_fraction < 0.5:
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")
    labels = np.array([bool(record["has_gold"]) for record in records], dtype=int)
    groups = np.array([page_group(record["id"]) for record in records])
    splitter = StratifiedGroupKFold(
        n_splits=round(1 / val_fraction), shuffle=True, random_state=seed
    )
    train_index, val_index = next(
        splitter.split(np.zeros(len(records)), labels, groups)
    )
    train = [dict(records[i]) for i in sorted(train_index)]
    val = [dict(records[i]) for i in sorted(val_index)]
    return train, val


def has_gold_ratio(records: Sequence[Mapping[str, Any]]) -> float:
    if not records:
        return 0.0
    return sum(bool(record["has_gold"]) for record in records) / len(records)


def build_stats(
    records: Sequence[Mapping[str, Any]],
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    seed: int,
) -> dict[str, Any]:
    train_groups = {page_group(record["id"]) for record in train}
    val_groups = {page_group(record["id"]) for record in val}
    return {
        "seed": seed,
        "n_total": len(records),
        "n_train": len(train),
        "n_val": len(val),
        "val_fraction": len(val) / len(records) if records else 0.0,
        "train_has_gold_ratio": has_gold_ratio(train),
        "val_has_gold_ratio": has_gold_ratio(val),
        "has_gold_ratio_delta": abs(has_gold_ratio(train) - has_gold_ratio(val)),
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "n_shared_groups": len(train_groups & val_groups),
        "val_refusal_count": sum(1 for record in val if not record["has_gold"]),
        "val_gold_count": sum(1 for record in val if record["has_gold"]),
    }


def validate(
    records: Sequence[Mapping[str, Any]],
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    financebench_records: Sequence[Mapping[str, Any]],
    questions_by_id: Mapping[str, str],
) -> None:
    if abs(len(train) + len(val) - len(records)) > 1:
        raise ValueError(
            f"Split sizes {len(train)}+{len(val)} do not sum to {len(records)} (+/-1)"
        )
    delta = abs(has_gold_ratio(train) - has_gold_ratio(val))
    if delta > HAS_GOLD_TOLERANCE:
        raise ValueError(
            f"has_gold ratio differs by {delta:.4f}, exceeds {HAS_GOLD_TOLERANCE}"
        )
    for name, split in (("train", train), ("val", val)):
        gold = sum(1 for record in split if record["has_gold"])
        refusal = len(split) - gold
        if gold < MIN_PER_STRATUM or refusal < MIN_PER_STRATUM:
            raise ValueError(
                f"{name} split has gold={gold} refusal={refusal}, "
                f"needs >={MIN_PER_STRATUM} of each"
            )
    financebench_ids = {record["question_id"] for record in financebench_records}
    overlap = {record["id"] for record in val} & financebench_ids
    if overlap:
        raise ValueError(f"val shares {len(overlap)} id(s) with FinanceBench")
    flagged, _ = find_question_overlap(
        as_question_records(val, questions_by_id), financebench_records
    )
    if flagged:
        raise ValueError(
            f"val shares {len(flagged)} near-duplicate question(s) with FinanceBench, "
            f"first: {flagged[0]['finqa_id']} vs {flagged[0]['financebench_id']} "
            f"(jaccard {flagged[0]['jaccard']:.3f})"
        )
    train_ids = {record["id"] for record in train}
    val_ids = {record["id"] for record in val}
    if train_ids & val_ids:
        raise ValueError(f"train and val share {len(train_ids & val_ids)} id(s)")
    shared_groups = {page_group(i) for i in train_ids} & {
        page_group(i) for i in val_ids
    }
    if shared_groups:
        raise ValueError(
            f"train and val share {len(shared_groups)} source page group(s)"
        )


def write_outputs(
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any],
    train_path: str | Path,
    val_path: str | Path,
    stats_path: str | Path,
) -> None:
    for path, split in ((train_path, train), (val_path, val)):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w") as handle:
            for record in split:
                handle.write(json.dumps(record) + "\n")
    with Path(stats_path).open("w") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=INPUT_PATH)
    parser.add_argument("--train-output", default=TRAIN_OUTPUT_PATH)
    parser.add_argument("--val-output", default=VAL_OUTPUT_PATH)
    parser.add_argument("--stats", default=STATS_PATH)
    parser.add_argument("--financebench", default=FINANCEBENCH_PATH)
    parser.add_argument("--clean", default=CLEAN_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    records = load_records(args.input)
    financebench_records = load_records(args.financebench)
    questions_by_id = load_questions_by_id(args.clean)
    train, val = split_records(records, seed=args.seed, val_fraction=args.val_fraction)
    validate(records, train, val, financebench_records, questions_by_id)
    stats = build_stats(records, train, val, args.seed)
    stats["n_val_questions_checked"] = len(as_question_records(val, questions_by_id))
    write_outputs(train, val, stats, args.train_output, args.val_output, args.stats)
    logger.info(
        "Split %d records into %d train / %d val (%.2f%%), "
        "has_gold %.4f vs %.4f, %d shared page groups",
        stats["n_total"],
        stats["n_train"],
        stats["n_val"],
        stats["val_fraction"] * 100,
        stats["train_has_gold_ratio"],
        stats["val_has_gold_ratio"],
        stats["n_shared_groups"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
