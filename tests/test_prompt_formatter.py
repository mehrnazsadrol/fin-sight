from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.prompt_template import PROMPT_TEMPLATE_HASH, REFUSAL_TEXT
from src.rag.prompt_formatter import (
    MAX_CONTEXT_TOKENS,
    PROMPT_VERSION,
    RAFT_FORMAT_HASH,
    RAFT_NUM_DOCS,
    count_doc_blocks,
    fit_chunks_to_budget,
    format_raft_prompt,
    is_refusal,
    matches_raft_structure,
    normalize_chunk,
    parse_response_citations,
)
from src.rag.retriever import RetrievedChunk

QUERY = "what was total revenue in fiscal 2022?"

RAFT_STRUCTURE = re.compile(
    r"^<\|system\|>\n.+<\|end\|>\n<\|user\|>\n.*Question: .+<\|end\|>\n"
    r"<\|assistant\|>\n$",
    re.S,
)


class FakeTokenizer:
    def __init__(self) -> None:
        self.index: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for word in text.split():
            self.index.setdefault(word, len(self.index))
            ids.append(self.index[word])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        reverse = {value: key for key, value in self.index.items()}
        return " ".join(reverse[token_id] for token_id in token_ids)


def make_chunk(text: str, score: float = 0.9, chunk_id: str = "c1") -> dict[str, Any]:
    return {
        "text": text,
        "score": score,
        "chunk_id": chunk_id,
        "ticker": "MSFT",
        "filing": "10-K",
        "fy": "2022",
        "section": "item_7",
    }


def make_chunks(n: int, words: int = 20) -> list[dict[str, Any]]:
    return [
        make_chunk(
            " ".join(f"word{i}x{j}" for j in range(words)), 0.9 - i / 100, f"c{i}"
        )
        for i in range(n)
    ]


def test_none_chunks_produce_refusal_prompt_with_query() -> None:
    result = format_raft_prompt(QUERY, None, FakeTokenizer())
    assert QUERY in result.prompt
    assert result.n_docs == 0
    assert result.context_tokens == 0
    assert "[doc_1]" not in result.prompt


def test_empty_chunks_behave_like_none() -> None:
    empty = format_raft_prompt(QUERY, [], FakeTokenizer())
    none = format_raft_prompt(QUERY, None, FakeTokenizer())
    assert empty.prompt == none.prompt
    assert empty.n_docs == 0


def test_refusal_prompt_carries_the_refusal_instruction() -> None:
    result = format_raft_prompt(QUERY, None, FakeTokenizer())
    assert REFUSAL_TEXT in result.prompt


def test_chunk_path_matches_raft_structure() -> None:
    result = format_raft_prompt(QUERY, make_chunks(4), FakeTokenizer())
    assert RAFT_STRUCTURE.fullmatch(result.prompt)


def test_refusal_path_matches_raft_structure() -> None:
    result = format_raft_prompt(QUERY, None, FakeTokenizer())
    assert RAFT_STRUCTURE.fullmatch(result.prompt)


def test_docs_are_numbered_from_one_contiguously() -> None:
    result = format_raft_prompt(QUERY, make_chunks(4), FakeTokenizer())
    indices = [int(m) for m in re.findall(r"\[doc_(\d+)\]", result.prompt)]
    assert indices == [1, 2, 3, 4]


def test_caps_doc_count_at_raft_num_docs() -> None:
    result = format_raft_prompt(QUERY, make_chunks(6), FakeTokenizer())
    assert result.n_docs == RAFT_NUM_DOCS
    assert len(result.dropped_chunk_ids) == 2


def test_drops_lowest_scoring_chunks_first() -> None:
    chunks = make_chunks(6)
    result = format_raft_prompt(QUERY, chunks, FakeTokenizer())
    assert set(result.dropped_chunk_ids) == {"c4", "c5"}


def test_context_stays_within_token_budget() -> None:
    result = format_raft_prompt(QUERY, make_chunks(4, words=400), FakeTokenizer())
    assert result.context_tokens <= MAX_CONTEXT_TOKENS


def test_custom_token_budget_is_respected() -> None:
    result = format_raft_prompt(
        QUERY, make_chunks(4, words=300), FakeTokenizer(), max_context_tokens=120
    )
    assert result.context_tokens <= 120


def test_oversized_chunks_are_recorded_as_truncated() -> None:
    result = format_raft_prompt(QUERY, make_chunks(2, words=400), FakeTokenizer())
    assert result.truncated_chunk_ids


def test_small_chunks_are_not_truncated() -> None:
    result = format_raft_prompt(QUERY, make_chunks(2, words=5), FakeTokenizer())
    assert result.truncated_chunk_ids == []


def test_fit_chunks_preserves_original_order_of_kept_chunks() -> None:
    chunks = make_chunks(4)
    kept, _, _ = fit_chunks_to_budget(chunks, FakeTokenizer())
    assert [chunk["chunk_id"] for chunk in kept] == ["c0", "c1", "c2", "c3"]


def test_fit_chunks_keeps_highest_scoring_when_budget_is_tight() -> None:
    chunks = make_chunks(4, words=200)
    kept, dropped, _ = fit_chunks_to_budget(
        chunks, FakeTokenizer(), max_context_tokens=180
    )
    assert [chunk["chunk_id"] for chunk in kept] == ["c0"]
    assert set(dropped) == {"c1", "c2", "c3"}


def test_n_docs_is_reported_for_confound_tracking() -> None:
    for count in (1, 2, 3, 4):
        result = format_raft_prompt(QUERY, make_chunks(count), FakeTokenizer())
        assert result.n_docs == count


def test_parse_response_citations_returns_sorted_indices() -> None:
    assert parse_response_citations(
        "Revenue rose [doc_3] and margin fell [doc_1]."
    ) == [
        1,
        3,
    ]


def test_parse_response_citations_deduplicates() -> None:
    assert parse_response_citations("[doc_2] and again [doc_2]") == [2]


def test_parse_response_citations_ignores_bare_brackets() -> None:
    assert parse_response_citations("see note [1] and table [3]") == []


def test_parse_response_citations_handles_no_citations() -> None:
    assert parse_response_citations(REFUSAL_TEXT) == []


def test_parse_response_citations_matches_training_answer_format() -> None:
    answer = "The ratio is approximately 31,903.61. [doc_4] (context)"
    assert parse_response_citations(answer) == [4]


def test_is_refusal_detects_the_canonical_wording() -> None:
    assert is_refusal(REFUSAL_TEXT)
    assert is_refusal(f"  {REFUSAL_TEXT}  ")
    assert not is_refusal("Revenue was $198B [doc_1].")


def test_format_hash_is_stable_and_covers_the_template() -> None:
    assert re.fullmatch(r"[0-9a-f]{12}", RAFT_FORMAT_HASH)
    assert PROMPT_VERSION == "raft-v1"


def test_prompt_template_hash_is_unchanged_by_this_ticket() -> None:
    assert PROMPT_TEMPLATE_HASH == "d0cc854f6135"


def test_formatter_output_matches_training_prompt_shape() -> None:
    with open("data/raft_train.jsonl") as handle:
        training_prompt = json.loads(handle.readline())["prompt"]
    result = format_raft_prompt(QUERY, make_chunks(4), FakeTokenizer())
    for marker in ("<|system|>", "<|user|>", "<|end|>", "<|assistant|>", "Question:"):
        assert marker in training_prompt
        assert marker in result.prompt


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 5, 6])
def test_never_exceeds_raft_num_docs(count: int) -> None:
    chunks = make_chunks(count) if count else None
    result = format_raft_prompt(QUERY, chunks, FakeTokenizer())
    assert result.n_docs <= RAFT_NUM_DOCS


def make_retrieved_chunks(n: int, words: int = 20) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            text=" ".join(f"word{i}x{j}" for j in range(words)),
            score=0.9 - i / 100,
            metadata={
                "chunk_id": f"c{i}",
                "ticker": "MSFT",
                "filing": "10-K",
                "fy": "2022",
                "section": "item_7",
            },
        )
        for i in range(n)
    ]


def test_accepts_real_retrieved_chunk_objects() -> None:
    result = format_raft_prompt(QUERY, make_retrieved_chunks(4), FakeTokenizer())
    assert result.n_docs == 4
    assert matches_raft_structure(result.prompt)
    assert "MSFT" in result.prompt


def test_retrieved_chunk_ids_are_real_not_placeholders() -> None:
    result = format_raft_prompt(QUERY, make_retrieved_chunks(6), FakeTokenizer())
    assert set(result.dropped_chunk_ids) == {"c4", "c5"}


def test_retrieved_chunk_and_flat_mapping_produce_identical_prompts() -> None:
    from_objects = format_raft_prompt(QUERY, make_retrieved_chunks(4), FakeTokenizer())
    from_mappings = format_raft_prompt(QUERY, make_chunks(4), FakeTokenizer())
    assert from_objects.prompt == from_mappings.prompt


def test_normalize_chunk_flattens_metadata() -> None:
    flat = normalize_chunk(make_retrieved_chunks(1)[0])
    assert flat["text"].startswith("word0")
    assert flat["chunk_id"] == "c0"
    assert flat["section"] == "item_7"
    assert flat["score"] == pytest.approx(0.9)


def test_normalize_chunk_passes_mappings_through() -> None:
    chunk = make_chunk("hello world")
    assert normalize_chunk(chunk) == chunk


def _training_records() -> list[dict[str, Any]]:
    path = Path("data/raft_train.jsonl")
    if not path.exists():
        pytest.skip("data/raft_train.jsonl not present; run scripts/build_raft.py")
    with path.open() as handle:
        return [json.loads(line) for _, line in zip(range(400), handle)]


def test_training_prompts_satisfy_the_structure_check() -> None:
    for record in _training_records():
        assert matches_raft_structure(record["prompt"])


def test_formatter_gold_path_matches_training_gold_doc_count() -> None:
    gold = [r for r in _training_records() if r["has_gold"]]
    training_counts = {count_doc_blocks(r["prompt"]) for r in gold}
    result = format_raft_prompt(QUERY, make_chunks(4), FakeTokenizer())
    assert count_doc_blocks(result.prompt) == RAFT_NUM_DOCS
    assert RAFT_NUM_DOCS in training_counts


def test_empty_retrieval_refusal_shape_is_out_of_distribution() -> None:
    refusals = [r for r in _training_records() if not r["has_gold"]]
    training_counts = [count_doc_blocks(r["prompt"]) for r in refusals]
    zero_doc = sum(1 for count in training_counts if count == 0)
    result = format_raft_prompt(QUERY, None, FakeTokenizer())
    assert count_doc_blocks(result.prompt) == 0
    assert zero_doc / len(training_counts) < 0.01


def test_real_tokenizer_respects_the_token_budget() -> None:
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "microsoft/Phi-3-mini-128k-instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Phi-3 tokenizer not present in the local HuggingFace cache")
    chunks = make_chunks(4, words=600)
    result = format_raft_prompt(QUERY, chunks, tokenizer, max_context_tokens=300)
    assert result.context_tokens <= 300
    assert matches_raft_structure(result.prompt)


def test_real_tokenizer_budget_holds_for_a_single_oversized_chunk() -> None:
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "microsoft/Phi-3-mini-128k-instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Phi-3 tokenizer not present in the local HuggingFace cache")
    result = format_raft_prompt(
        QUERY, make_chunks(1, words=2000), tokenizer, max_context_tokens=50
    )
    assert result.context_tokens <= 50
