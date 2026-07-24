from __future__ import annotations

import argparse
import random
import sys

from src.prompt_template import (
    PROMPT_TEMPLATE_HASH,
    PROMPT_TEMPLATE_VERSION,
    SYSTEM_INSTRUCTION,
    format_prompt,
)
from src.rag.chunker import get_tokenizer
from src.utils.seed import DEFAULT_SEED, set_seed

DEFAULT_DB_PATH = "data/chroma_db"
COLLECTION_NAME = "finsight_filings"
NUM_EXAMPLES = 50
CHUNKS_PER_EXAMPLE = 4
MAX_PROMPT_TOKENS = 1024
QUESTION = (
    "What was the company's total revenue for fiscal year 2018 and how did it "
    "change compared to the prior fiscal year?"
)


def sample_chunks(db_path: str, count: int) -> list[dict[str, str]]:
    import chromadb

    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(COLLECTION_NAME)
    total = collection.count()
    offsets = sorted(random.sample(range(total), count))
    chunks = []
    for offset in offsets:
        record = collection.get(
            limit=1, offset=offset, include=["documents", "metadatas"]
        )
        chunks.append({"text": record["documents"][0], **record["metadatas"][0]})
    return chunks


def check_chat_template_parity(tokenizer, prompt_chunks, question: str) -> bool:
    manual = format_prompt(question, prompt_chunks, tokenizer)
    user_content = manual.split("<|user|>\n", 1)[1].rsplit("<|end|>", 1)[0]
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    return rendered == manual


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    set_seed(args.seed)

    tokenizer = get_tokenizer()
    chunks = sample_chunks(args.db_path, NUM_EXAMPLES * CHUNKS_PER_EXAMPLE)

    token_counts = []
    for i in range(NUM_EXAMPLES):
        group = chunks[i * CHUNKS_PER_EXAMPLE : (i + 1) * CHUNKS_PER_EXAMPLE]
        prompt = format_prompt(QUESTION, group, tokenizer)
        token_counts.append(len(tokenizer.encode(prompt, add_special_tokens=False)))

    over_budget = [count for count in token_counts if count > MAX_PROMPT_TOKENS]
    parity = check_chat_template_parity(
        tokenizer, chunks[:CHUNKS_PER_EXAMPLE], QUESTION
    )

    print(f"template_version={PROMPT_TEMPLATE_VERSION} hash={PROMPT_TEMPLATE_HASH}")
    print(f"examples={NUM_EXAMPLES} k={CHUNKS_PER_EXAMPLE} budget={MAX_PROMPT_TOKENS}")
    mean_tokens = sum(token_counts) / len(token_counts)
    print(
        f"tokens min={min(token_counts)} mean={mean_tokens:.1f} "
        f"max={max(token_counts)}"
    )
    print(f"apply_chat_template parity: {'OK' if parity else 'DIVERGED'}")

    if over_budget:
        print(f"FAIL: {len(over_budget)}/{NUM_EXAMPLES} prompts exceed budget")
        return 1
    if not parity:
        print("FAIL: manual construction diverges from apply_chat_template")
        return 1
    print("PASS: 100% of smoke prompts within budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
