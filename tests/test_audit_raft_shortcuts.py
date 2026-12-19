from __future__ import annotations

import random

import pytest

from scripts.audit_raft_shortcuts import (
    audit,
    doc_features,
    parse_docs,
    row_vector,
    section_vocabulary,
)
from src.prompt_template import format_prompt


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


WORDS = "revenue cost margin segment growth demand pricing volume cash debt".split()


def body(rng: random.Random, numeric: bool) -> str:
    words = [rng.choice(WORDS) for _ in range(rng.randint(15, 30))]
    if numeric:
        words.extend(f"{rng.randint(100, 9999)} |" for _ in range(6))
    return " ".join(words)


def make_rows(
    planted: bool,
    n_groups: int = 30,
    per_group: int = 6,
    singleton_distractors: bool = False,
) -> list[dict]:
    rng = random.Random(3)
    rows = []
    for group_index in range(n_groups):
        group = f"T{group_index}"
        for row_index in range(per_group):
            has_gold = row_index % 4 != 0
            other = f"O{rng.randint(0, 99)}"
            docs = []
            for slot in range(4):
                is_gold = has_gold and slot == 0
                if slot < 2:
                    ticker = group
                elif singleton_distractors:
                    ticker = f"S{slot}{rng.randint(0, 99)}"
                else:
                    ticker = other
                docs.append(
                    {
                        "text": body(
                            rng, numeric=is_gold if planted else rng.random() < 0.5
                        ),
                        "ticker": ticker,
                        "filing": "10-K",
                        "fy": 2015,
                        "section": rng.choice(["item_7", "item_8"]),
                        "chunk_id": f"{group}_{row_index}_{slot}",
                        "gold": is_gold,
                    }
                )
            rng.shuffle(docs)
            position = next((i + 1 for i, doc in enumerate(docs) if doc["gold"]), 0)
            rows.append(
                {
                    "prompt": format_prompt("what was revenue?", docs, WordTokenizer()),
                    "has_gold": has_gold,
                    "gold_position": position,
                    "group": group,
                }
            )
    return rows


def test_parse_docs_reads_every_header_and_body():
    rows = make_rows(planted=False, n_groups=1, per_group=1)
    docs = parse_docs(rows[0]["prompt"])
    assert [doc["index"] for doc in docs] == [1, 2, 3, 4]
    assert all(doc["question"] == "what was revenue?" for doc in docs)
    assert {doc["ticker_count"] for doc in docs} == {2}
    assert all(doc["filing"] == "10-K" and doc["fy"] == "2015" for doc in docs)
    assert all(doc["body"] and "Question:" not in doc["body"] for doc in docs)


def test_doc_features_measure_surface_cues():
    features = doc_features({"body": "AB 12 | x"})
    assert features["digit_share"] == 2 / 9
    assert features["pipe_density"] == 1 / 9
    assert features["upper_share"] == 2 / 3


def test_row_vector_has_a_fixed_width():
    rows = make_rows(planted=False, n_groups=2, per_group=2)
    sections = section_vocabulary(rows)
    widths = {len(row_vector(row, sections)) for row in rows}
    assert len(widths) == 1


def test_audit_catches_a_planted_gold_cue():
    report = audit(make_rows(planted=True), seed=7)
    assert report["position_all_docs"]["accuracy"] > 0.9
    assert not report["gates"]["position_all_docs"]
    assert not report["passed"]


def test_audit_passes_rows_without_cues():
    report = audit(make_rows(planted=False, n_groups=60, per_group=8), seed=7)
    assert report["gates"]["position_all_docs"]
    assert report["gates"]["position_same_company"]
    assert report["gates"]["refusal_auc"]
    assert report["passed"]


def test_audit_catches_a_company_count_cue():
    report = audit(make_rows(planted=False, singleton_distractors=True), seed=7)
    assert not report["gates"]["position_all_docs"]


def test_row_docs_rejects_a_row_that_does_not_parse():
    row = {**make_rows(planted=False, n_groups=1, per_group=1)[0], "prompt": "x"}
    with pytest.raises(ValueError):
        audit([row], seed=7)
