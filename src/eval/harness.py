from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import torch
import transformers

from src.prompt_template import (
    PROMPT_TEMPLATE_HASH,
    PROMPT_TEMPLATE_VERSION,
    format_prompt,
    format_prompt_no_context,
)
from src.rag.retriever import RetrievedChunk, retrieve, retrieve_from_eval_doc
from src.utils.seed import DEFAULT_SEED, set_seed

DEFAULT_TOP_K = 4
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_RESULTS_DIR = "results"
RETRIEVAL_SCOPE_SHARED = "shared"
RETRIEVAL_SCOPE_DOCUMENT = "document"
RETRIEVAL_SCOPES = (RETRIEVAL_SCOPE_SHARED, RETRIEVAL_SCOPE_DOCUMENT)

RECORD_SCHEMA: dict[str, type] = {
    "id": str,
    "question": str,
    "prediction": str,
    "prompt_tokens": int,
    "generation_tokens": int,
    "retrieved_chunk_ids": list,
}


class RetrieverProtocol(Protocol):
    def retrieve(
        self, query: str, k: int, doc_name: str | None = None
    ) -> list[RetrievedChunk] | None: ...


class ChromaRetriever:
    def __init__(self, collection: Any, encoder: Any) -> None:
        self.collection = collection
        self.encoder = encoder

    def retrieve(
        self, query: str, k: int, doc_name: str | None = None
    ) -> list[RetrievedChunk] | None:
        if doc_name is None:
            return retrieve(query, self.collection, self.encoder, top_k=k)
        return retrieve_from_eval_doc(
            query, self.collection, self.encoder, doc_name, top_k=k
        )


def validate_record(record: Mapping[str, Any]) -> None:
    for key, expected_type in RECORD_SCHEMA.items():
        if key not in record:
            raise ValueError(f"Record missing required key: {key}")
        if not isinstance(record[key], expected_type):
            raise ValueError(
                f"Record key {key!r} has type {type(record[key]).__name__}, "
                f"expected {expected_type.__name__}"
            )
    if not all(isinstance(item, str) for item in record["retrieved_chunk_ids"]):
        raise ValueError("retrieved_chunk_ids must contain only strings")


def _questions_sha256(questions: Sequence[Mapping[str, Any]]) -> str:
    serialized = "\n".join(
        f"{item['question_id']}\t{item['question']}" for item in questions
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def _git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_completed_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
            validate_record(record)
        except (json.JSONDecodeError, ValueError):
            break
        records.append(record)
    return records


class EvalHarness:
    def __init__(
        self,
        model_name_or_path: str,
        retriever: RetrieverProtocol | None = None,
        use_rag: bool = False,
        top_k: int = DEFAULT_TOP_K,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        device: str = "cpu",
        model: Any = None,
        tokenizer: Any = None,
        retrieval_scope: str = RETRIEVAL_SCOPE_SHARED,
    ) -> None:
        if use_rag and retriever is None:
            raise ValueError("use_rag=True requires a retriever")
        if (model is None) != (tokenizer is None):
            raise ValueError("model and tokenizer must be provided together")
        if retrieval_scope not in RETRIEVAL_SCOPES:
            raise ValueError(
                f"retrieval_scope must be one of {RETRIEVAL_SCOPES}, "
                f"got {retrieval_scope!r}"
            )
        if retrieval_scope == RETRIEVAL_SCOPE_DOCUMENT and not use_rag:
            raise ValueError("retrieval_scope='document' requires use_rag=True")
        self.model_name_or_path = model_name_or_path
        self.retriever = retriever
        self.use_rag = use_rag
        self.retrieval_scope = retrieval_scope
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.device = next(model.parameters()).device
        else:
            self.device = device
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                model_name_or_path
            )
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                model_name_or_path
            ).to(device)
        self.model.eval()

    def _retrieve(self, item: Mapping[str, Any]) -> list[RetrievedChunk] | None:
        if self.retrieval_scope == RETRIEVAL_SCOPE_SHARED:
            return self.retriever.retrieve(item["question"], k=self.top_k)
        doc_name = item.get("doc_name")
        if not doc_name:
            raise ValueError(
                f"retrieval_scope='document' needs a doc_name for "
                f"{item.get('question_id')!r}"
            )
        return self.retriever.retrieve(
            item["question"], k=self.top_k, doc_name=doc_name
        )

    def _build_prompt(self, item: Mapping[str, Any]) -> tuple[str, list[str]]:
        question = item["question"]
        if not self.use_rag:
            return format_prompt_no_context(question), []
        chunks = self._retrieve(item)
        if chunks is None:
            chunks = []
        chunk_maps = [{"text": chunk.text, **chunk.metadata} for chunk in chunks]
        chunk_ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        return format_prompt(question, chunk_maps, self.tokenizer), chunk_ids

    def _generate(self, prompt: str) -> tuple[str, int, int]:
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
        new_token_ids = output_ids[0, prompt_tokens:]
        prediction = self.tokenizer.decode(
            new_token_ids, skip_special_tokens=True
        ).strip()
        return prediction, prompt_tokens, len(new_token_ids)

    def run(
        self,
        questions: Sequence[Mapping[str, Any]],
        run_id: str | None = None,
        results_dir: str = DEFAULT_RESULTS_DIR,
        seed: int = DEFAULT_SEED,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        set_seed(seed)
        if run_id is None:
            run_id = time.strftime("%Y%m%d-%H%M%S")
        run_dir = Path(results_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        predictions_path = run_dir / "raw_predictions.jsonl"
        completed = load_completed_records(predictions_path)
        answered = {record["id"]: record for record in completed}
        with predictions_path.open("w") as handle:
            for record in completed:
                handle.write(json.dumps(record) + "\n")

        records = []
        with predictions_path.open("a") as handle:
            for item in questions:
                existing = answered.get(item["question_id"])
                if existing is not None:
                    records.append(existing)
                    continue
                prompt, chunk_ids = self._build_prompt(item)
                prediction, prompt_tokens, generation_tokens = self._generate(prompt)
                record = {
                    "id": item["question_id"],
                    "question": item["question"],
                    "prediction": prediction,
                    "prompt_tokens": prompt_tokens,
                    "generation_tokens": generation_tokens,
                    "retrieved_chunk_ids": chunk_ids,
                }
                validate_record(record)
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()

        meta = {
            "run_id": run_id,
            "model_name_or_path": self.model_name_or_path,
            "use_rag": self.use_rag,
            "retrieval_scope": self.retrieval_scope if self.use_rag else None,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "seed": seed,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "prompt_template_hash": PROMPT_TEMPLATE_HASH,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "git_sha": _git_sha(),
            "num_questions": len(questions),
            "questions_sha256": _questions_sha256(questions),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "device": str(self.device),
        }
        if extra_meta:
            overlap = sorted(meta.keys() & extra_meta.keys())
            if overlap:
                raise ValueError(
                    f"extra_meta overrides reserved run_meta keys: {overlap}"
                )
            meta.update(extra_meta)
        with (run_dir / "run_meta.json").open("w") as handle:
            json.dump(meta, handle, indent=2)

        return records
