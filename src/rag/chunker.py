from __future__ import annotations

from typing import Any, Mapping

DEFAULT_MAX_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 50
TOKENIZER_MODEL_ID = "microsoft/Phi-3-mini-128k-instruct"

SOURCE_SET_CORPUS = "corpus"
SOURCE_SET_EVAL = "eval"

_TOKENIZER: Any | None = None


def get_tokenizer() -> Any:
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(
            TOKENIZER_MODEL_ID, trust_remote_code=False
        )
    return _TOKENIZER


def count_tokens(text: str, tokenizer: Any | None = None) -> int:
    active = tokenizer if tokenizer is not None else get_tokenizer()
    return len(active.encode(text, add_special_tokens=False))


def chunk_section(
    text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    tokenizer: Any | None = None,
) -> list[str]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be non-negative and below max_tokens.")
    stripped = text.strip()
    if not stripped:
        return []
    active = tokenizer if tokenizer is not None else get_tokenizer()
    token_ids = active.encode(stripped, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [stripped]
    step = max_tokens - overlap_tokens
    chunks: list[str] = []
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + max_tokens]
        if not window:
            break
        decoded = active.decode(window).strip()
        if decoded:
            chunks.append(decoded)
        if start + max_tokens >= len(token_ids):
            break
    return chunks


def build_chunk_id(ticker: str, fy: int | str, section: str, index: int) -> str:
    return f"{ticker}_{fy}_{section}_{index}"


def chunk_document(
    sections: Mapping[str, str],
    ticker: str,
    filing: str,
    fy: int | str,
    parse_path: str,
    source_set: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for section, body in sections.items():
        pieces = chunk_section(
            body,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            tokenizer=tokenizer,
        )
        for index, piece in enumerate(pieces):
            records.append(
                {
                    "text": piece,
                    "ticker": ticker,
                    "filing": filing,
                    "fy": fy,
                    "section": section,
                    "chunk_id": build_chunk_id(ticker, fy, section, index),
                    "parse_path": parse_path,
                    "source_set": source_set,
                }
            )
    return records
