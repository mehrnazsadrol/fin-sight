from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

PROMPT_TEMPLATE_VERSION = "v2"
MAX_CHUNK_TOKENS = 240

REFUSAL_TEXT = "This isn't covered in the provided documents."

SYSTEM_INSTRUCTION = (
    "You are a financial analyst assistant. Answer the question using only the "
    "provided documents. Cite the supporting document as [doc_k] together with its "
    "section name. If the answer cannot be found in the provided documents, reply "
    f'exactly: "{REFUSAL_TEXT}"'
)

NO_CONTEXT_SYSTEM_INSTRUCTION = (
    "You are a financial analyst assistant. Answer the question concisely."
)

_DOC_HEADER = "[doc_{index}] ({ticker} {filing} FY{fy} — {section}):"
_PROMPT_STRUCTURE = (
    "<|system|>\n{system}<|end|>\n<|user|>\n{user}<|end|>\n<|assistant|>\n"
)

PROMPT_TEMPLATE_HASH = hashlib.sha256(
    "\x1e".join(
        [
            PROMPT_TEMPLATE_VERSION,
            SYSTEM_INSTRUCTION,
            NO_CONTEXT_SYSTEM_INSTRUCTION,
            _DOC_HEADER,
            _PROMPT_STRUCTURE,
            str(MAX_CHUNK_TOKENS),
        ]
    ).encode()
).hexdigest()[:12]


def truncate_to_tokens(
    text: str, tokenizer: Any, max_tokens: int = MAX_CHUNK_TOKENS
) -> str:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    return tokenizer.decode(token_ids[:max_tokens])


def format_prompt(
    question: str, chunks: Sequence[Mapping[str, Any]], tokenizer: Any
) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        header = _DOC_HEADER.format(
            index=index,
            ticker=chunk["ticker"],
            filing=chunk["filing"],
            fy=chunk["fy"],
            section=chunk["section"],
        )
        body = truncate_to_tokens(chunk["text"], tokenizer)
        blocks.append(f"{header}\n{body}")
    user = "\n\n".join([*blocks, f"Question: {question}"])
    return _PROMPT_STRUCTURE.format(system=SYSTEM_INSTRUCTION, user=user)


def format_prompt_no_context(question: str) -> str:
    return _PROMPT_STRUCTURE.format(
        system=NO_CONTEXT_SYSTEM_INSTRUCTION, user=f"Question: {question}"
    )
