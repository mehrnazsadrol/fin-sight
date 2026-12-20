from __future__ import annotations

import hashlib
import re

from src import prompt_template
from src.prompt_template import (
    MAX_CHUNK_TOKENS,
    NO_CONTEXT_SYSTEM_INSTRUCTION,
    PROMPT_TEMPLATE_HASH,
    PROMPT_TEMPLATE_VERSION,
    SYSTEM_INSTRUCTION,
    format_prompt,
    format_prompt_no_context,
    truncate_to_tokens,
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


def make_chunk(text: str, section: str = "Risk Factors") -> dict[str, str]:
    return {
        "text": text,
        "ticker": "MMM",
        "filing": "10-K",
        "fy": "2018",
        "section": section,
    }


QUESTION = "What was total revenue in fiscal year 2018?"


def test_chunks_present_with_headers() -> None:
    chunks = [make_chunk("Revenue was $32.8 billion."), make_chunk("Cost rose 4%.")]
    prompt = format_prompt(QUESTION, chunks, FakeTokenizer())
    assert "Revenue was $32.8 billion." in prompt
    assert "Cost rose 4%." in prompt
    assert "[doc_1] (MMM 10-K FY2018 — Risk Factors):" in prompt
    assert SYSTEM_INSTRUCTION in prompt


def test_question_present() -> None:
    prompt = format_prompt(QUESTION, [make_chunk("Some text.")], FakeTokenizer())
    assert f"Question: {QUESTION}" in prompt


def test_doc_indices_one_based_sequential() -> None:
    chunks = [make_chunk(f"chunk number {i}") for i in range(4)]
    prompt = format_prompt(QUESTION, chunks, FakeTokenizer())
    indices = [int(match) for match in re.findall(r"\[doc_(\d+)\]", prompt)]
    assert indices == [1, 2, 3, 4]


def test_empty_chunk_list_valid() -> None:
    prompt = format_prompt(QUESTION, [], FakeTokenizer())
    assert prompt.startswith("<|system|>\n")
    assert prompt.endswith("<|assistant|>\n")
    assert f"Question: {QUESTION}" in prompt
    assert not re.search(r"\[doc_\d+\]", prompt)


def test_long_chunk_truncated() -> None:
    tokenizer = FakeTokenizer()
    long_text = " ".join(f"word{i}" for i in range(MAX_CHUNK_TOKENS + 50))
    prompt = format_prompt(QUESTION, [make_chunk(long_text)], tokenizer)
    assert f"word{MAX_CHUNK_TOKENS - 1}" in prompt
    assert f"word{MAX_CHUNK_TOKENS}" not in prompt


def test_truncate_to_tokens_noop_when_short() -> None:
    tokenizer = FakeTokenizer()
    text = "short text stays intact"
    assert truncate_to_tokens(text, tokenizer) == text


def test_no_context_prompt_valid() -> None:
    prompt = format_prompt_no_context(QUESTION)
    assert prompt.startswith("<|system|>\n")
    assert prompt.endswith("<|assistant|>\n")
    assert NO_CONTEXT_SYSTEM_INSTRUCTION in prompt
    assert SYSTEM_INSTRUCTION not in prompt
    assert f"Question: {QUESTION}" in prompt
    assert not re.search(r"\[doc_\d+\]", prompt)


def test_version_and_hash_exported() -> None:
    assert PROMPT_TEMPLATE_VERSION == "v2"
    assert MAX_CHUNK_TOKENS == 240
    assert re.fullmatch(r"[0-9a-f]{12}", PROMPT_TEMPLATE_HASH)


def test_hash_covers_chunk_cap() -> None:
    parts = [
        PROMPT_TEMPLATE_VERSION,
        SYSTEM_INSTRUCTION,
        NO_CONTEXT_SYSTEM_INSTRUCTION,
        prompt_template._DOC_HEADER,
        prompt_template._PROMPT_STRUCTURE,
    ]

    def digest(items: list[str]) -> str:
        return hashlib.sha256("\x1e".join(items).encode()).hexdigest()[:12]

    assert PROMPT_TEMPLATE_HASH == digest([*parts, str(MAX_CHUNK_TOKENS)])
    assert PROMPT_TEMPLATE_HASH != digest([*parts, "180"])
