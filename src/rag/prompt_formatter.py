from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from src.prompt_template import (
    MAX_CHUNK_TOKENS,
    PROMPT_TEMPLATE_HASH,
    REFUSAL_TEXT,
    format_prompt,
    truncate_to_tokens,
)

PROMPT_VERSION = "raft-v1"
RAFT_NUM_DOCS = 4
MAX_CONTEXT_TOKENS = 700

CITATION_PATTERN = re.compile(r"\[doc_(\d+)\]")

RAFT_STRUCTURE_PATTERN = re.compile(
    r"^<\|system\|>\n.+?<\|end\|>\n<\|user\|>\n.*?Question: .+?<\|end\|>\n"
    r"<\|assistant\|>\n$",
    re.S,
)

RAFT_FORMAT_HASH = hashlib.sha256(
    "\x1e".join(
        [
            PROMPT_VERSION,
            PROMPT_TEMPLATE_HASH,
            str(RAFT_NUM_DOCS),
            str(MAX_CONTEXT_TOKENS),
            str(MAX_CHUNK_TOKENS),
        ]
    ).encode()
).hexdigest()[:12]


@dataclass(frozen=True)
class FormattedPrompt:
    prompt: str
    n_docs: int
    context_tokens: int
    dropped_chunk_ids: list[str] = field(default_factory=list)
    truncated_chunk_ids: list[str] = field(default_factory=list)


def normalize_chunk(chunk: Any) -> dict[str, Any]:
    if isinstance(chunk, Mapping):
        return dict(chunk)
    metadata = dict(getattr(chunk, "metadata", None) or {})
    return {**metadata, "text": chunk.text, "score": getattr(chunk, "score", None)}


def matches_raft_structure(prompt: str) -> bool:
    return RAFT_STRUCTURE_PATTERN.fullmatch(prompt) is not None


def count_doc_blocks(prompt: str) -> int:
    return len(CITATION_PATTERN.findall(prompt.split("Question:")[0]))


def _chunk_id(chunk: Mapping[str, Any], index: int) -> str:
    for key in ("chunk_id", "chroma_id", "id"):
        value = chunk.get(key)
        if value is not None:
            return str(value)
    return f"chunk_{index}"


def _score(chunk: Mapping[str, Any]) -> float:
    value = chunk.get("score")
    return float(value) if value is not None else 0.0


def _token_count(text: str, tokenizer: Any) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def fit_chunks_to_budget(
    chunks: Sequence[Any],
    tokenizer: Any,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    max_docs: int = RAFT_NUM_DOCS,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    normalized = [normalize_chunk(chunk) for chunk in chunks]
    ordered = sorted(enumerate(normalized), key=lambda pair: -_score(pair[1]))
    kept: list[tuple[int, dict[str, Any]]] = []
    dropped: list[str] = []
    truncated: list[str] = []
    remaining = max_context_tokens
    for position, (original_index, chunk) in enumerate(ordered):
        identifier = _chunk_id(chunk, original_index)
        if position >= max_docs or remaining <= 0:
            dropped.append(identifier)
            continue
        allowance = min(MAX_CHUNK_TOKENS, remaining)
        text = str(chunk["text"])
        if _token_count(text, tokenizer) > allowance:
            text = truncate_to_tokens(text, tokenizer, allowance)
            truncated.append(identifier)
        used = _token_count(text, tokenizer)
        if used == 0:
            dropped.append(identifier)
            continue
        remaining -= used
        kept.append((original_index, {**dict(chunk), "text": text}))
    kept.sort(key=lambda pair: pair[0])
    return [chunk for _, chunk in kept], dropped, truncated


def format_raft_prompt(
    query: str,
    chunks: Sequence[Any] | None,
    tokenizer: Any,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    max_docs: int = RAFT_NUM_DOCS,
) -> FormattedPrompt:
    if not chunks:
        return FormattedPrompt(
            prompt=format_prompt(query, [], tokenizer),
            n_docs=0,
            context_tokens=0,
        )
    kept, dropped, truncated = fit_chunks_to_budget(
        chunks, tokenizer, max_context_tokens, max_docs
    )
    context_tokens = sum(_token_count(str(chunk["text"]), tokenizer) for chunk in kept)
    return FormattedPrompt(
        prompt=format_prompt(query, kept, tokenizer),
        n_docs=len(kept),
        context_tokens=context_tokens,
        dropped_chunk_ids=dropped,
        truncated_chunk_ids=truncated,
    )


def parse_response_citations(response: str) -> list[int]:
    seen: dict[int, None] = {}
    for match in CITATION_PATTERN.finditer(response):
        seen.setdefault(int(match.group(1)), None)
    return sorted(seen)


def is_refusal(response: str) -> bool:
    return REFUSAL_TEXT.lower() in response.strip().lower()
