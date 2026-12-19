from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.eval.retrieval_metrics import overlap_coefficient, token_set
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

DEFAULT_ROWS = "data/raft_v2/raft_v2_train.jsonl"
DEFAULT_OUTPUT = "data/raft_v2/shortcut_audit.json"
POSITION_MARGIN = 0.10
SAME_COMPANY_MARGIN = 0.05
REFUSAL_AUC_MAX = 0.55
LEARNERS = ("logistic", "boosting")
N_DOCS = 4
N_FOLDS = 5
N_BOOTSTRAP = 1000
TOP_SECTIONS = 12
DOC_FEATURES = (
    "upper_share",
    "digit_share",
    "pipe_density",
    "log_length",
    "question_overlap",
    "ticker_share",
)

_DOC = re.compile(
    r"\[doc_(?P<index>\d+)\] \((?P<ticker>\S+) (?P<filing>\S+) FY(?P<fy>\S+) — "
    r"(?P<section>.+?)\):\n(?P<body>.*?)(?=\n\n\[doc_\d+\] |\n\nQuestion: )",
    re.DOTALL,
)


_QUESTION = re.compile(r"\n\nQuestion: (?P<question>.*?)<\|end\|>", re.DOTALL)


def parse_docs(prompt: str) -> list[dict[str, Any]]:
    question_match = _QUESTION.search(prompt)
    question = question_match.group("question") if question_match else ""
    docs = [match.groupdict() for match in _DOC.finditer(prompt)]
    tickers = Counter(doc["ticker"] for doc in docs)
    for doc in docs:
        doc["index"] = int(doc["index"])
        doc["question"] = question
        doc["ticker_count"] = tickers[doc["ticker"]]
    return docs


def row_docs(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    docs = parse_docs(row["prompt"])
    if [doc["index"] for doc in docs] != list(range(1, N_DOCS + 1)):
        raise ValueError(f"row {row.get('id')} does not parse into {N_DOCS} docs")
    return docs


def doc_features(doc: Mapping[str, Any]) -> dict[str, float]:
    body = str(doc["body"])
    letters = [char for char in body if char.isalpha()]
    length = max(len(body), 1)
    question_tokens = token_set(str(doc.get("question", "")))
    return {
        "upper_share": sum(char.isupper() for char in letters) / max(len(letters), 1),
        "digit_share": sum(char.isdigit() for char in body) / length,
        "pipe_density": body.count("|") / length,
        "log_length": float(np.log1p(len(body))),
        "question_overlap": overlap_coefficient(question_tokens, token_set(body)),
        "ticker_share": float(doc.get("ticker_count", 1)) / N_DOCS,
    }


def section_vocabulary(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    counts: Counter[str] = Counter(
        doc["section"] for row in rows for doc in row_docs(row)
    )
    return [section for section, _ in counts.most_common(TOP_SECTIONS)]


def doc_vector(
    doc: Mapping[str, Any],
    group: str,
    sections: Sequence[str],
    with_company: bool,
) -> list[float]:
    features = doc_features(doc)
    vector = [features[name] for name in DOC_FEATURES]
    vector.extend(1.0 if doc["section"] == section else 0.0 for section in sections)
    if with_company:
        vector.append(1.0 if doc["ticker"] == group else 0.0)
    return vector


def make_learner(name: str, seed: int) -> Any:
    if name == "boosting":
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    return LogisticRegression(max_iter=1000, random_state=seed)


def cross_val_scores(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
    learner: str = "logistic",
) -> np.ndarray:
    scores = np.zeros(len(labels))
    n_folds = min(N_FOLDS, len(set(groups.tolist())))
    for train_index, test_index in GroupKFold(n_splits=n_folds).split(
        features, labels, groups
    ):
        if len(set(labels[train_index].tolist())) < 2:
            scores[test_index] = labels[train_index].mean()
            continue
        scaler = StandardScaler().fit(features[train_index])
        model = make_learner(learner, seed)
        model.fit(scaler.transform(features[train_index]), labels[train_index])
        scores[test_index] = model.predict_proba(
            scaler.transform(features[test_index])
        )[:, 1]
    return scores


def bootstrap_interval(
    hits: Sequence[int], seed: int, n_resamples: int = N_BOOTSTRAP
) -> tuple[float, float]:
    values = np.array(hits, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_resamples, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def position_accuracy(
    rows: Sequence[Mapping[str, Any]],
    sections: Sequence[str],
    seed: int,
    same_company_only: bool,
    learner: str = "logistic",
) -> dict[str, Any]:
    vectors, labels, groups, owners = [], [], [], []
    for row_index, row in enumerate(rows):
        for doc in row_docs(row):
            if same_company_only and doc["ticker"] != row["group"]:
                continue
            vectors.append(doc_vector(doc, row["group"], sections, False))
            labels.append(1 if doc["index"] == row["gold_position"] else 0)
            groups.append(row["group"])
            owners.append(row_index)
    if not vectors:
        return {"accuracy": 0.0, "chance": 0.0, "ci": [0.0, 0.0], "n_rows": 0}
    scores = cross_val_scores(
        np.array(vectors), np.array(labels), np.array(groups), seed, learner
    )
    best: dict[int, tuple[float, int]] = {}
    candidates: Counter[int] = Counter(owners)
    for score, label, owner in zip(scores, labels, owners):
        if owner not in best or score > best[owner][0]:
            best[owner] = (float(score), label)
    hits = [label for _, label in best.values()]
    accuracy = sum(hits) / len(hits)
    chance = float(np.mean([1 / candidates[owner] for owner in best]))
    return {
        "accuracy": accuracy,
        "chance": chance,
        "ci": list(bootstrap_interval(hits, seed)),
        "n_rows": len(best),
    }


def row_vector(row: Mapping[str, Any], sections: Sequence[str]) -> list[float]:
    docs = row_docs(row)
    matrix = np.array([doc_vector(doc, row["group"], sections, True) for doc in docs])
    return [
        float(len(docs)),
        *matrix.mean(axis=0).tolist(),
        *matrix.min(axis=0).tolist(),
        *matrix.max(axis=0).tolist(),
    ]


def refusal_auc(
    rows: Sequence[Mapping[str, Any]],
    sections: Sequence[str],
    seed: int,
    learner: str = "logistic",
) -> float:
    features = np.array([row_vector(row, sections) for row in rows])
    labels = np.array([0 if row["has_gold"] else 1 for row in rows])
    groups = np.array([row["group"] for row in rows])
    if len(set(labels.tolist())) < 2:
        return 0.5
    return float(
        roc_auc_score(labels, cross_val_scores(features, labels, groups, seed, learner))
    )


def worst(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    name = max(results, key=lambda key: results[key]["accuracy"])
    return {**results[name], "learner": name}


def audit(rows: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    sections = section_vocabulary(rows)
    answerable = [row for row in rows if row["has_gold"]]
    all_docs = worst(
        {
            learner: position_accuracy(answerable, sections, seed, False, learner)
            for learner in LEARNERS
        }
    )
    same_company = worst(
        {
            learner: position_accuracy(answerable, sections, seed, True, learner)
            for learner in LEARNERS
        }
    )
    aucs = {learner: refusal_auc(rows, sections, seed, learner) for learner in LEARNERS}
    auc = max(aucs.values())
    gates = {
        "position_all_docs": all_docs["accuracy"]
        <= all_docs["chance"] + POSITION_MARGIN,
        "position_same_company": same_company["accuracy"]
        <= same_company["chance"] + SAME_COMPANY_MARGIN,
        "refusal_auc": auc <= REFUSAL_AUC_MAX,
    }
    return {
        "n_rows": len(rows),
        "n_answerable": len(answerable),
        "sections": sections,
        "position_all_docs": all_docs,
        "position_same_company": same_company,
        "refusal_auc": auc,
        "refusal_auc_by_learner": aucs,
        "thresholds": {
            "position_margin": POSITION_MARGIN,
            "same_company_margin": SAME_COMPANY_MARGIN,
            "refusal_auc_max": REFUSAL_AUC_MAX,
        },
        "gates": gates,
        "passed": all(gates.values()),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default=DEFAULT_ROWS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args(argv)
    set_seed(args.seed)
    rows = [
        json.loads(line) for line in Path(args.rows).read_text().splitlines() if line
    ]
    report = audit(rows, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    logger.info("Shortcut audit: %s", json.dumps(report["gates"]))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
