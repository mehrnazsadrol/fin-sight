from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.train.smoke import (
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LR_SCHEDULER,
    MAX_LENGTH,
    OPTIM,
    PER_DEVICE_BATCH_SIZE,
    TEXT_FIELD,
    WARMUP_RATIO,
    build_text_dataset,
    load_records,
    losses_from_log_history,
    restore_fp32_trainable_params,
)
from src.utils.seed import DEFAULT_SEED, set_seed

TRAIN_PATH = "data/raft_train_final.jsonl"
VAL_PATH = "data/raft_val.jsonl"

WANDB_PROJECT = "finsight-ft"

NUM_EPOCHS = 1
EVAL_STEPS = 100
SAVE_STEPS = 100
LOGGING_STEPS = 10
EARLY_STOPPING_PATIENCE = 3
PACKING = True
EVAL_PACKING = False
BEST_DIR_NAME = "best"


@dataclass(frozen=True)
class TrainResult:
    completed_steps: int
    max_steps: int
    first_train_loss: float
    last_train_loss: float
    eval_losses: tuple[float, ...]
    best_eval_loss: float
    best_model_checkpoint: str | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    runtime_seconds: float
    wandb_url: str | None

    @property
    def stopped_early(self) -> bool:
        return self.completed_steps < self.max_steps

    @property
    def final_eval_loss(self) -> float:
        return self.eval_losses[-1]


def eval_losses_from_log_history(
    log_history: Sequence[Mapping[str, Any]],
) -> list[float]:
    return [float(entry["eval_loss"]) for entry in log_history if "eval_loss" in entry]


def init_wandb_run(run_name: str) -> str | None:
    import wandb

    if wandb.run is None:
        wandb.init(project=WANDB_PROJECT, name=run_name)
    return wandb.run.url if wandb.run is not None else None


def build_train_config(
    output_dir: str,
    compute_dtype_is_bf16: bool,
    seed: int = DEFAULT_SEED,
) -> Any:
    from trl import SFTConfig

    return SFTConfig(
        output_dir=output_dir,
        max_length=MAX_LENGTH,
        packing=PACKING,
        eval_packing=EVAL_PACKING,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_ratio=WARMUP_RATIO,
        optim=OPTIM,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=compute_dtype_is_bf16,
        fp16=not compute_dtype_is_bf16,
        gradient_checkpointing=False,
        report_to=["wandb"],
        seed=seed,
        dataset_text_field=TEXT_FIELD,
    )


def run_full_training(
    model: Any,
    tokenizer: Any,
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    output_dir: str,
    seed: int = DEFAULT_SEED,
    resume_from_checkpoint: bool | str = False,
) -> TrainResult:
    import time

    import torch
    from datasets import Dataset
    from transformers import EarlyStoppingCallback
    from trl import SFTTrainer

    set_seed(seed)
    train_dataset = Dataset.from_list(
        build_text_dataset(train_records, tokenizer.eos_token)
    )
    eval_dataset = Dataset.from_list(
        build_text_dataset(val_records, tokenizer.eos_token)
    )
    config = build_train_config(
        output_dir=output_dir,
        compute_dtype_is_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        seed=seed,
    )
    wandb_url = init_wandb_run(run_name=f"raft-ep1-seed{seed}")
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)
        ],
    )
    if config.fp16:
        restore_fp32_trainable_params(model)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=resume_from_checkpoint or None)
    runtime = time.perf_counter() - started
    trainer.save_model(str(Path(output_dir) / BEST_DIR_NAME))
    train_losses = losses_from_log_history(trainer.state.log_history)
    eval_losses = eval_losses_from_log_history(trainer.state.log_history)
    if not train_losses or not eval_losses:
        raise RuntimeError(
            "Training produced no logged train/eval losses; check logging_steps"
        )
    return TrainResult(
        completed_steps=int(trainer.state.global_step),
        max_steps=int(trainer.state.max_steps),
        first_train_loss=train_losses[0],
        last_train_loss=train_losses[-1],
        eval_losses=tuple(eval_losses),
        best_eval_loss=min(eval_losses),
        best_model_checkpoint=trainer.state.best_model_checkpoint,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        runtime_seconds=runtime,
        wandb_url=wandb_url,
    )


def load_train_val_records(
    train_path: str | Path = TRAIN_PATH,
    val_path: str | Path = VAL_PATH,
) -> tuple[list[dict], list[dict]]:
    return load_records(train_path, limit=None), load_records(val_path, limit=None)
