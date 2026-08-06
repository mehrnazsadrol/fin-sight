from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.utils.seed import DEFAULT_SEED

TRAIN_PATH = "data/raft_train_final.jsonl"
SMOKE_PATH = "data/raft_smoke_50.jsonl"

SMOKE_EXAMPLES = 50
MAX_LENGTH = 1024
MAX_STEPS = 20
PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
LOGGING_STEPS = 1
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
LR_SCHEDULER = "cosine"
OPTIM = "paged_adamw_8bit"
PACKING = True
TEXT_FIELD = "text"

VRAM_HEADROOM_WARN_BYTES = 14 * 1024**3

OOM_GUIDANCE = (
    "CUDA OOM during the seq_len={max_length} smoke test.\n"
    "Peak allocated: {allocated_gib:.2f} GiB | peak reserved: {reserved_gib:.2f} GiB\n"
    "Next steps, in order: re-enable gradient checkpointing (trades ~30-40% speed "
    "for activation memory), then raise gradient_accumulation_steps to 16 (keeps "
    "the effective batch, halves live activations). Do NOT lower max_length below "
    "1024 until both have been tried, and do NOT raise it above 1024 until a full "
    "epoch completes."
)


@dataclass(frozen=True)
class SmokeResult:
    completed_steps: int
    first_loss: float
    last_loss: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    runtime_seconds: float
    oom: bool = False

    @property
    def loss_decreased(self) -> bool:
        return self.last_loss < self.first_loss

    @property
    def has_headroom(self) -> bool:
        return self.peak_reserved_bytes < VRAM_HEADROOM_WARN_BYTES


def load_records(path: str | Path, limit: int | None = SMOKE_EXAMPLES) -> list[dict]:
    records = []
    with Path(path).open() as handle:
        for line in handle:
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def build_text_example(record: Mapping[str, Any], eos_token: str) -> dict[str, str]:
    text = f"{record['prompt']}{record['answer']}"
    if not text.endswith(eos_token):
        text = f"{text}{eos_token}"
    return {TEXT_FIELD: text}


def build_text_dataset(
    records: Sequence[Mapping[str, Any]], eos_token: str
) -> list[dict[str, str]]:
    return [build_text_example(record, eos_token) for record in records]


def losses_from_log_history(
    log_history: Sequence[Mapping[str, Any]],
) -> list[float]:
    return [float(entry["loss"]) for entry in log_history if "loss" in entry]


def format_oom_message(
    allocated_bytes: int, reserved_bytes: int, max_length: int = MAX_LENGTH
) -> str:
    return OOM_GUIDANCE.format(
        max_length=max_length,
        allocated_gib=allocated_bytes / 1024**3,
        reserved_gib=reserved_bytes / 1024**3,
    )


def restore_fp32_trainable_params(model: Any) -> None:
    import torch

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)


def run_smoke_test(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    output_dir: str,
    max_length: int = MAX_LENGTH,
    max_steps: int = MAX_STEPS,
    seed: int = DEFAULT_SEED,
) -> SmokeResult:
    import time

    import torch
    from datasets import Dataset
    from trl import SFTTrainer

    dataset = Dataset.from_list(build_text_dataset(records, tokenizer.eos_token))
    config = build_sft_config(
        output_dir=output_dir,
        compute_dtype_is_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        max_length=max_length,
        max_steps=max_steps,
        seed=seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    if config.fp16:
        restore_fp32_trainable_params(model)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        trainer.train()
    except torch.OutOfMemoryError:
        return SmokeResult(
            completed_steps=0,
            first_loss=float("nan"),
            last_loss=float("nan"),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            runtime_seconds=time.perf_counter() - started,
            oom=True,
        )
    runtime = time.perf_counter() - started
    losses = losses_from_log_history(trainer.state.log_history)
    if not losses:
        raise RuntimeError("Training produced no logged losses; check logging_steps")
    return SmokeResult(
        completed_steps=int(trainer.state.global_step),
        first_loss=losses[0],
        last_loss=losses[-1],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        runtime_seconds=runtime,
    )


def build_sft_config(
    output_dir: str,
    compute_dtype_is_bf16: bool,
    max_length: int = MAX_LENGTH,
    max_steps: int = MAX_STEPS,
    seed: int = DEFAULT_SEED,
) -> Any:
    from trl import SFTConfig

    return SFTConfig(
        output_dir=output_dir,
        max_length=max_length,
        packing=PACKING,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        max_steps=max_steps,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_ratio=WARMUP_RATIO,
        optim=OPTIM,
        logging_steps=LOGGING_STEPS,
        bf16=compute_dtype_is_bf16,
        fp16=not compute_dtype_is_bf16,
        gradient_checkpointing=False,
        report_to=[],
        save_strategy="no",
        seed=seed,
        dataset_text_field=TEXT_FIELD,
    )
