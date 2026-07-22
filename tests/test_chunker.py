from __future__ import annotations

import pytest

from src.rag.chunker import (
    SOURCE_SET_CORPUS,
    SOURCE_SET_EVAL,
    build_chunk_id,
    chunk_document,
    chunk_section,
    count_tokens,
)
from src.rag.parser import PARSE_PATH_HTML, PARSE_PATH_PDF_TEXT

EXPECTED_KEYS = {
    "text",
    "ticker",
    "filing",
    "fy",
    "section",
    "chunk_id",
    "parse_path",
    "source_set",
}


class FakeTokenizer:
    def __init__(self) -> None:
        self.vocabulary: list[str] = []
        self.index: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self.index:
                self.index[word] = len(self.vocabulary)
                self.vocabulary.append(word)
            ids.append(self.index[word])
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.vocabulary[token_id] for token_id in ids)


@pytest.fixture
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


def words(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


def test_count_tokens_uses_injected_tokenizer(tokenizer):
    assert count_tokens("alpha beta gamma", tokenizer=tokenizer) == 3


def test_short_section_is_a_single_chunk(tokenizer):
    chunks = chunk_section(
        words(10), max_tokens=20, overlap_tokens=5, tokenizer=tokenizer
    )
    assert chunks == [words(10)]


def test_empty_section_yields_no_chunks(tokenizer):
    assert chunk_section("   \n  ", tokenizer=tokenizer) == []


def test_chunks_never_exceed_max_tokens(tokenizer):
    chunks = chunk_section(
        words(1000), max_tokens=100, overlap_tokens=20, tokenizer=tokenizer
    )
    assert len(chunks) > 1
    assert all(count_tokens(chunk, tokenizer=tokenizer) <= 100 for chunk in chunks)


def test_consecutive_chunks_overlap(tokenizer):
    chunks = chunk_section(
        words(300), max_tokens=100, overlap_tokens=20, tokenizer=tokenizer
    )
    for current, following in zip(chunks, chunks[1:]):
        tail = current.split()[-20:]
        head = following.split()[:20]
        assert tail == head


def test_chunks_cover_the_whole_section(tokenizer):
    chunks = chunk_section(
        words(250), max_tokens=100, overlap_tokens=25, tokenizer=tokenizer
    )
    assert chunks[0].split()[0] == "w0"
    assert chunks[-1].split()[-1] == "w249"


def test_zero_overlap_is_allowed(tokenizer):
    chunks = chunk_section(
        words(200), max_tokens=50, overlap_tokens=0, tokenizer=tokenizer
    )
    assert len(chunks) == 4


def test_invalid_overlap_rejected(tokenizer):
    with pytest.raises(ValueError):
        chunk_section(words(10), max_tokens=50, overlap_tokens=50, tokenizer=tokenizer)


def test_invalid_max_tokens_rejected(tokenizer):
    with pytest.raises(ValueError):
        chunk_section(words(10), max_tokens=0, tokenizer=tokenizer)


def test_build_chunk_id_format():
    assert build_chunk_id("AAPL", 2023, "item_7a", 4) == "AAPL_2023_item_7a_4"


def test_chunk_ids_follow_contract_and_restart_per_section(tokenizer):
    records = chunk_document(
        {"item_1": words(250), "item_7": words(60)},
        ticker="AMZN",
        filing="10-K",
        fy=2022,
        parse_path=PARSE_PATH_HTML,
        source_set=SOURCE_SET_CORPUS,
        max_tokens=100,
        overlap_tokens=20,
        tokenizer=tokenizer,
    )
    item_1_ids = [r["chunk_id"] for r in records if r["section"] == "item_1"]
    item_7_ids = [r["chunk_id"] for r in records if r["section"] == "item_7"]
    assert item_1_ids == [f"AMZN_2022_item_1_{i}" for i in range(len(item_1_ids))]
    assert item_7_ids == ["AMZN_2022_item_7_0"]


def test_metadata_is_complete_for_corpus_documents(tokenizer):
    records = chunk_document(
        {"item_8": words(40)},
        ticker="KO",
        filing="10-K",
        fy=2021,
        parse_path=PARSE_PATH_HTML,
        source_set=SOURCE_SET_CORPUS,
        tokenizer=tokenizer,
    )
    record = records[0]
    assert set(record) == EXPECTED_KEYS
    assert record["ticker"] == "KO"
    assert record["filing"] == "10-K"
    assert record["fy"] == 2021
    assert record["section"] == "item_8"
    assert record["parse_path"] == PARSE_PATH_HTML
    assert record["source_set"] == SOURCE_SET_CORPUS


def test_metadata_tags_eval_documents_with_pdf_text_parse_path(tokenizer):
    records = chunk_document(
        {"window_0": words(40)},
        ticker="3M",
        filing="10-K",
        fy=2018,
        parse_path=PARSE_PATH_PDF_TEXT,
        source_set=SOURCE_SET_EVAL,
        tokenizer=tokenizer,
    )
    assert records[0]["parse_path"] == PARSE_PATH_PDF_TEXT
    assert records[0]["source_set"] == SOURCE_SET_EVAL
    assert records[0]["chunk_id"] == "3M_2018_window_0_0"


def test_empty_sections_produce_no_records(tokenizer):
    assert (
        chunk_document(
            {"item_1": "  "},
            ticker="KO",
            filing="10-K",
            fy=2021,
            parse_path=PARSE_PATH_HTML,
            source_set=SOURCE_SET_CORPUS,
            tokenizer=tokenizer,
        )
        == []
    )
