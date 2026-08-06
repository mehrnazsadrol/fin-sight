from __future__ import annotations

import pytest

import src.train.train as train_module
from src.train.smoke import MAX_LENGTH, TEXT_FIELD
from src.train.train import (
    EARLY_STOPPING_PATIENCE,
    EVAL_STEPS,
    NUM_EPOCHS,
    SAVE_STEPS,
    WANDB_PROJECT,
    TrainResult,
    build_train_config,
    eval_losses_from_log_history,
    init_wandb_run,
    load_train_val_records,
    run_full_training,
)

EOS = "<|endoftext|>"


def _record(prompt: str = "<|user|>\nQ<|end|>\n<|assistant|>\n", answer: str = "A"):
    return {
        "prompt": prompt,
        "answer": answer,
        "has_gold": True,
        "id": "X/2020/p.pdf-1",
    }


def _result(**overrides):
    fields = dict(
        completed_steps=600,
        max_steps=660,
        first_train_loss=2.0,
        last_train_loss=1.1,
        eval_losses=(1.5, 1.3, 1.4),
        best_eval_loss=1.3,
        best_model_checkpoint="out/checkpoint-200",
        peak_allocated_bytes=1,
        peak_reserved_bytes=2,
        runtime_seconds=3.0,
        wandb_url="https://wandb.test/run",
    )
    fields.update(overrides)
    return TrainResult(**fields)


def test_train_config_keeps_ft3_baseline_hyperparameters() -> None:
    config = build_train_config("/tmp/finsight-train", compute_dtype_is_bf16=False)
    assert config.max_length == MAX_LENGTH == 1024
    assert config.packing is True
    assert config.per_device_train_batch_size == 1
    assert config.per_device_eval_batch_size == 1
    assert config.gradient_accumulation_steps == 8
    assert config.learning_rate == pytest.approx(2e-4)
    assert config.lr_scheduler_type == "cosine"
    assert config.warmup_ratio == pytest.approx(0.03)
    assert getattr(config.optim, "value", config.optim) == "paged_adamw_8bit"
    assert config.gradient_checkpointing is False
    assert config.dataset_text_field == TEXT_FIELD


def test_train_config_runs_one_epoch_not_max_steps() -> None:
    config = build_train_config("/tmp/finsight-train", compute_dtype_is_bf16=False)
    assert config.num_train_epochs == NUM_EPOCHS == 1
    assert config.max_steps == -1


def test_train_config_evaluates_and_saves_on_steps() -> None:
    config = build_train_config("/tmp/finsight-train", compute_dtype_is_bf16=False)
    assert str(getattr(config.eval_strategy, "value", config.eval_strategy)) == "steps"
    assert str(getattr(config.save_strategy, "value", config.save_strategy)) == "steps"
    assert config.eval_steps == EVAL_STEPS == 100
    assert config.save_steps == SAVE_STEPS == 100


def test_train_config_selects_best_checkpoint_by_eval_loss() -> None:
    config = build_train_config("/tmp/finsight-train", compute_dtype_is_bf16=False)
    assert config.load_best_model_at_end is True
    assert config.metric_for_best_model == "eval_loss"
    assert config.greater_is_better is False


def test_train_config_packs_train_but_not_eval() -> None:
    config = build_train_config("/tmp/finsight-train", compute_dtype_is_bf16=False)
    assert config.packing is True
    assert config.eval_packing is False


def test_train_config_reports_to_wandb() -> None:
    config = build_train_config("/tmp/finsight-train", compute_dtype_is_bf16=False)
    assert config.report_to == ["wandb"]


def test_train_config_selects_precision_from_hardware() -> None:
    for is_bf16 in (True, False):
        config = build_train_config(
            "/tmp/finsight-train", compute_dtype_is_bf16=is_bf16
        )
        assert config.bf16 is is_bf16
        assert config.fp16 is not is_bf16
        assert not (config.bf16 and config.fp16)


def test_eval_losses_from_log_history_filters_eval_entries() -> None:
    history = [
        {"loss": 2.0, "step": 10},
        {"eval_loss": 1.5, "step": 100},
        {"lr": 1e-4},
        {"eval_loss": 1.3, "step": 200},
    ]
    assert eval_losses_from_log_history(history) == [1.5, 1.3]


def test_train_result_reports_early_stop() -> None:
    assert _result(completed_steps=400, max_steps=660).stopped_early
    assert not _result(completed_steps=660, max_steps=660).stopped_early


def test_train_result_final_eval_loss_is_last() -> None:
    assert _result().final_eval_loss == 1.4


def test_init_wandb_run_starts_run_in_project(monkeypatch) -> None:
    import wandb

    captured = {}

    class FakeRun:
        url = "https://wandb.test/run"

    def fake_init(**kwargs):
        captured.update(kwargs)
        monkeypatch.setattr(wandb, "run", FakeRun(), raising=False)

    monkeypatch.setattr(wandb, "run", None, raising=False)
    monkeypatch.setattr(wandb, "init", fake_init, raising=False)
    url = init_wandb_run(run_name="raft-ep1-seed42")
    assert captured["project"] == WANDB_PROJECT == "finsight-ft"
    assert captured["name"] == "raft-ep1-seed42"
    assert url == "https://wandb.test/run"


def test_init_wandb_run_honors_existing_run(monkeypatch) -> None:
    import wandb

    class FakeRun:
        url = "https://wandb.test/existing"

    def fail_init(**kwargs):
        raise AssertionError("init must not be called when a run exists")

    monkeypatch.setattr(wandb, "run", FakeRun(), raising=False)
    monkeypatch.setattr(wandb, "init", fail_init, raising=False)
    assert init_wandb_run(run_name="x") == "https://wandb.test/existing"


class FakeTrainerState:
    def __init__(self, log_history, global_step, max_steps, best_model_checkpoint):
        self.log_history = log_history
        self.global_step = global_step
        self.max_steps = max_steps
        self.best_model_checkpoint = best_model_checkpoint


class FakeTrainer:
    def __init__(self, log_history, global_step=660, max_steps=660, **kwargs):
        self.kwargs = kwargs
        self.state = FakeTrainerState(
            log_history, global_step, max_steps, "out/checkpoint-200"
        )
        self.train_calls = []
        self.saved_to = None

    def train(self, resume_from_checkpoint=None):
        self.train_calls.append(resume_from_checkpoint)

    def save_model(self, path):
        self.saved_to = path


class FakeTokenizer:
    eos_token = EOS


class FakeModel:
    def parameters(self):
        return []


HISTORY = [
    {"loss": 2.0, "step": 10},
    {"eval_loss": 1.5, "step": 100},
    {"loss": 1.2, "step": 200},
    {"eval_loss": 1.3, "step": 200},
]


def _patch_cuda(monkeypatch, bf16: bool = False):
    import torch

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 7)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 9)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16)


def _run(monkeypatch, tmp_path, trainer_holder, bf16=False, model=None, **kwargs):
    import trl

    def factory(**kw):
        trainer_holder.append(FakeTrainer(HISTORY, **kw))
        return trainer_holder[-1]

    _patch_cuda(monkeypatch, bf16=bf16)
    monkeypatch.setattr(trl, "SFTTrainer", factory)
    monkeypatch.setattr(
        train_module, "init_wandb_run", lambda run_name: "https://wandb.test/run"
    )
    return run_full_training(
        model=model if model is not None else FakeModel(),
        tokenizer=FakeTokenizer(),
        train_records=[_record() for _ in range(4)],
        val_records=[_record() for _ in range(2)],
        output_dir=str(tmp_path),
        **kwargs,
    )


def test_run_full_training_wires_datasets_and_early_stopping(
    monkeypatch, tmp_path
) -> None:
    from transformers import EarlyStoppingCallback

    trainers = []
    result = _run(monkeypatch, tmp_path, trainers)
    trainer = trainers[0]
    assert len(trainer.kwargs["train_dataset"]) == 4
    assert len(trainer.kwargs["eval_dataset"]) == 2
    callbacks = trainer.kwargs["callbacks"]
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], EarlyStoppingCallback)
    assert callbacks[0].early_stopping_patience == EARLY_STOPPING_PATIENCE == 3
    assert trainer.train_calls == [None]
    assert trainer.saved_to == str(tmp_path / "best")
    assert result.completed_steps == 660
    assert result.eval_losses == (1.5, 1.3)
    assert result.best_eval_loss == 1.3
    assert result.wandb_url == "https://wandb.test/run"


def test_run_full_training_passes_resume_path(monkeypatch, tmp_path) -> None:
    trainers = []
    _run(
        monkeypatch,
        tmp_path,
        trainers,
        resume_from_checkpoint="out/checkpoint-400",
    )
    assert trainers[0].train_calls == ["out/checkpoint-400"]


def test_run_full_training_restores_fp32_adapters_only_under_fp16(
    monkeypatch, tmp_path
) -> None:
    import torch

    def tiny_model():
        param = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))

        class TinyModel:
            def parameters(self):
                return [param]

        return TinyModel(), param

    trainers = []
    model, param = tiny_model()
    _run(monkeypatch, tmp_path, trainers, bf16=False, model=model)
    assert param.dtype == torch.float32

    trainers = []
    model, param = tiny_model()
    _run(monkeypatch, tmp_path, trainers, bf16=True, model=model)
    assert param.dtype == torch.bfloat16


def test_load_train_val_records_reads_both_files(tmp_path) -> None:
    import json

    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"
    train_file.write_text("".join(json.dumps(_record()) + "\n" for _ in range(3)))
    val_file.write_text(json.dumps(_record()) + "\n")
    train, val = load_train_val_records(train_file, val_file)
    assert len(train) == 3
    assert len(val) == 1
    assert train[0]["has_gold"] is True


def test_trl_padding_free_collator_emits_position_ids_not_attention_mask() -> None:
    import torch
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    collator = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=True)
    batch = collator.torch_call(
        [{"input_ids": [11, 12, 13, 21, 22], "seq_lengths": [3, 2]}]
    )
    assert "attention_mask" not in batch
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1]]
    assert torch.equal(batch["input_ids"], torch.tensor([[11, 12, 13, 21, 22]]))


def test_packed_position_ids_produce_block_diagonal_sdpa_mask() -> None:
    import torch
    from transformers.masking_utils import (
        and_masks,
        causal_mask_function,
        find_packed_sequence_indices,
        packed_sequence_mask_function,
        sdpa_mask,
    )

    position_ids = torch.tensor([[0, 1, 2, 0, 1]])
    packed = find_packed_sequence_indices(position_ids)
    assert packed.tolist() == [[0, 0, 0, 1, 1]]

    mask = sdpa_mask(
        batch_size=1,
        q_length=5,
        kv_length=5,
        mask_function=and_masks(
            causal_mask_function, packed_sequence_mask_function(packed)
        ),
        allow_is_causal_skip=False,
    )
    mask = mask[0, 0]
    for q in range(3):
        for kv in range(3, 5):
            assert not mask[q, kv]
    for q in range(3, 5):
        for kv in range(3):
            assert not mask[q, kv]
    for q in range(5):
        for kv in range(5):
            same_block = (q < 3) == (kv < 3)
            assert mask[q, kv] == (same_block and kv <= q)
