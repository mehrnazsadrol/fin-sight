from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.train.smoke import (
    GRADIENT_ACCUMULATION_STEPS,
    MAX_LENGTH,
    MAX_STEPS,
    OPTIM,
    PER_DEVICE_BATCH_SIZE,
    SMOKE_EXAMPLES,
    SMOKE_PATH,
    TEXT_FIELD,
    SmokeResult,
    build_sft_config,
    build_text_dataset,
    build_text_example,
    format_oom_message,
    load_records,
    losses_from_log_history,
    restore_fp32_trainable_params,
)

EOS = "<|endoftext|>"


def _record(prompt: str = "<|user|>\nQ<|end|>\n<|assistant|>\n", answer: str = "A"):
    return {
        "prompt": prompt,
        "answer": answer,
        "has_gold": True,
        "id": "X/2020/p.pdf-1",
    }


def test_build_text_example_concatenates_prompt_and_answer() -> None:
    example = build_text_example(_record(), EOS)
    assert example[TEXT_FIELD].startswith("<|user|>")
    assert "A" in example[TEXT_FIELD]


def test_build_text_example_appends_eos() -> None:
    example = build_text_example(_record(), EOS)
    assert example[TEXT_FIELD].endswith(EOS)


def test_build_text_example_does_not_double_append_eos() -> None:
    example = build_text_example(_record(answer=f"A{EOS}"), EOS)
    assert example[TEXT_FIELD].count(EOS) == 1


def test_build_text_dataset_uses_the_configured_field() -> None:
    dataset = build_text_dataset([_record(), _record()], EOS)
    assert len(dataset) == 2
    assert all(set(item) == {TEXT_FIELD} for item in dataset)


def test_load_records_respects_the_limit(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(_record()) for _ in range(120)) + "\n")
    assert len(load_records(path, limit=50)) == 50
    assert len(load_records(path, limit=None)) == 120


def test_losses_from_log_history_skips_entries_without_loss() -> None:
    history = [
        {"loss": 2.5, "step": 1},
        {"learning_rate": 1e-4},
        {"loss": 1.8, "step": 2},
        {"train_runtime": 12.0},
    ]
    assert losses_from_log_history(history) == [2.5, 1.8]


def test_losses_from_log_history_handles_no_losses() -> None:
    assert losses_from_log_history([{"train_runtime": 1.0}]) == []


def test_smoke_result_reports_loss_decrease() -> None:
    result = SmokeResult(20, 2.4, 1.1, 1, 1, 60.0)
    assert result.loss_decreased


def test_smoke_result_reports_loss_increase() -> None:
    result = SmokeResult(20, 1.1, 2.4, 1, 1, 60.0)
    assert not result.loss_decreased


def test_smoke_result_flags_missing_headroom() -> None:
    tight = SmokeResult(20, 2.0, 1.0, 1, 15 * 1024**3, 60.0)
    roomy = SmokeResult(20, 2.0, 1.0, 1, 9 * 1024**3, 60.0)
    assert not tight.has_headroom
    assert roomy.has_headroom


def test_oom_message_is_actionable_and_names_grad_accum_first() -> None:
    message = format_oom_message(11 * 1024**3, 13 * 1024**3)
    assert "gradient_accumulation_steps to 16" in message
    assert "11.00 GiB" in message
    assert "13.00 GiB" in message
    assert "Do NOT lower max_length" in message


def test_sft_config_matches_the_ticket_hyperparameters() -> None:
    config = build_sft_config("/tmp/finsight-smoke", compute_dtype_is_bf16=False)
    assert config.max_length == MAX_LENGTH == 1024
    assert config.packing is True
    assert config.per_device_train_batch_size == PER_DEVICE_BATCH_SIZE == 1
    assert config.gradient_accumulation_steps == GRADIENT_ACCUMULATION_STEPS == 8
    assert config.max_steps == MAX_STEPS == 20
    assert config.logging_steps == 1
    assert getattr(config.optim, "value", config.optim) == OPTIM


def test_sft_config_uses_fp16_on_t4() -> None:
    config = build_sft_config("/tmp/finsight-smoke", compute_dtype_is_bf16=False)
    assert config.fp16 is True
    assert config.bf16 is False


def test_sft_config_never_sets_both_precisions() -> None:
    for is_bf16 in (True, False):
        config = build_sft_config("/tmp/finsight-smoke", compute_dtype_is_bf16=is_bf16)
        assert not (config.bf16 and config.fp16)


def test_sft_config_keeps_baseline_learning_rate_and_schedule() -> None:
    config = build_sft_config("/tmp/finsight-smoke", compute_dtype_is_bf16=False)
    assert config.learning_rate == pytest.approx(2e-4)
    assert config.lr_scheduler_type == "cosine"


def test_sft_config_disables_gradient_checkpointing_for_speed() -> None:
    config = build_sft_config("/tmp/finsight-smoke", compute_dtype_is_bf16=False)
    assert config.gradient_checkpointing is False


def test_sft_config_uses_language_modeling_dataset_field() -> None:
    config = build_sft_config("/tmp/finsight-smoke", compute_dtype_is_bf16=False)
    assert config.dataset_text_field == TEXT_FIELD
    assert config.completion_only_loss is None


def test_smoke_example_count_matches_ticket() -> None:
    assert SMOKE_EXAMPLES == 50


class FakeTrainerState:
    def __init__(self, log_history, global_step):
        self.log_history = log_history
        self.global_step = global_step


class FakeTrainer:
    def __init__(self, log_history, global_step=MAX_STEPS, raise_oom=False, **kwargs):
        self.state = FakeTrainerState(log_history, global_step)
        self._raise_oom = raise_oom

    def train(self):
        if self._raise_oom:
            raise __import__("torch").OutOfMemoryError("CUDA out of memory")


class FakeTokenizer:
    eos_token = EOS


class FakeModel:
    def parameters(self):
        return []


def _patch_cuda(monkeypatch, allocated: int, reserved: int, bf16: bool = False):
    import torch

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: reserved)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16)


def _patch_trainer(monkeypatch, trainer_factory):
    import trl

    monkeypatch.setattr(trl, "SFTTrainer", trainer_factory)


def test_run_smoke_test_reports_losses_and_vram(monkeypatch, tmp_path) -> None:
    from src.train.smoke import run_smoke_test

    history = [{"loss": 2.6, "step": 1}, {"lr": 1e-4}, {"loss": 1.2, "step": 20}]
    _patch_cuda(monkeypatch, allocated=8 * 1024**3, reserved=9 * 1024**3)
    _patch_trainer(monkeypatch, lambda **kw: FakeTrainer(history))

    result = run_smoke_test(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        records=[_record() for _ in range(4)],
        output_dir=str(tmp_path),
    )
    assert result.oom is False
    assert result.completed_steps == MAX_STEPS
    assert result.first_loss == 2.6
    assert result.last_loss == 1.2
    assert result.loss_decreased
    assert result.peak_allocated_bytes == 8 * 1024**3
    assert result.peak_reserved_bytes == 9 * 1024**3
    assert result.has_headroom
    assert result.runtime_seconds >= 0


def test_run_smoke_test_handles_oom(monkeypatch, tmp_path) -> None:
    from src.train.smoke import run_smoke_test

    _patch_cuda(monkeypatch, allocated=11 * 1024**3, reserved=15 * 1024**3)
    _patch_trainer(monkeypatch, lambda **kw: FakeTrainer([], raise_oom=True))

    result = run_smoke_test(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        records=[_record() for _ in range(4)],
        output_dir=str(tmp_path),
    )
    assert result.oom is True
    assert result.completed_steps == 0
    assert result.peak_reserved_bytes == 15 * 1024**3
    assert not result.has_headroom


def test_run_smoke_test_raises_when_no_loss_was_logged(monkeypatch, tmp_path) -> None:
    from src.train.smoke import run_smoke_test

    _patch_cuda(monkeypatch, allocated=1, reserved=1)
    _patch_trainer(monkeypatch, lambda **kw: FakeTrainer([{"train_runtime": 3.0}]))

    with pytest.raises(RuntimeError, match="no logged losses"):
        run_smoke_test(
            model=FakeModel(),
            tokenizer=FakeTokenizer(),
            records=[_record() for _ in range(4)],
            output_dir=str(tmp_path),
        )


def test_run_smoke_test_selects_precision_from_hardware(monkeypatch, tmp_path) -> None:
    from src.train.smoke import run_smoke_test

    captured = {}

    def factory(**kwargs):
        captured["args"] = kwargs["args"]
        return FakeTrainer([{"loss": 2.0}, {"loss": 1.0}])

    _patch_cuda(monkeypatch, allocated=1, reserved=1, bf16=False)
    _patch_trainer(monkeypatch, factory)
    run_smoke_test(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        records=[_record()],
        output_dir=str(tmp_path),
    )
    assert captured["args"].fp16 is True
    assert captured["args"].bf16 is False

    _patch_cuda(monkeypatch, allocated=1, reserved=1, bf16=True)
    run_smoke_test(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        records=[_record()],
        output_dir=str(tmp_path),
    )
    assert captured["args"].bf16 is True
    assert captured["args"].fp16 is False


def test_restore_fp32_trainable_params_casts_only_trainable() -> None:
    import torch

    trainable = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    frozen = torch.nn.Parameter(
        torch.zeros(2, dtype=torch.bfloat16), requires_grad=False
    )

    class TinyModel:
        def parameters(self):
            return [trainable, frozen]

    restore_fp32_trainable_params(TinyModel())
    assert trainable.dtype == torch.float32
    assert frozen.dtype == torch.bfloat16


def test_run_smoke_test_undoes_trl_bf16_adapter_cast_only_under_fp16(
    monkeypatch, tmp_path
) -> None:
    import torch

    from src.train.smoke import run_smoke_test

    def tiny_model():
        param = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))

        class TinyModel:
            def parameters(self):
                return [param]

        return TinyModel(), param

    _patch_trainer(
        monkeypatch, lambda **kw: FakeTrainer([{"loss": 2.0}, {"loss": 1.0}])
    )

    _patch_cuda(monkeypatch, allocated=1, reserved=1, bf16=False)
    model, param = tiny_model()
    run_smoke_test(
        model=model,
        tokenizer=FakeTokenizer(),
        records=[_record()],
        output_dir=str(tmp_path),
    )
    assert param.dtype == torch.float32

    _patch_cuda(monkeypatch, allocated=1, reserved=1, bf16=True)
    model, param = tiny_model()
    run_smoke_test(
        model=model,
        tokenizer=FakeTokenizer(),
        records=[_record()],
        output_dir=str(tmp_path),
    )
    assert param.dtype == torch.bfloat16


def test_committed_smoke_fixture_is_present_and_sized() -> None:
    records = load_records(SMOKE_PATH, limit=None)
    assert len(records) == SMOKE_EXAMPLES
    assert all({"prompt", "answer", "has_gold"} <= set(r) for r in records)
    assert any(r["has_gold"] for r in records)
    assert any(not r["has_gold"] for r in records)


def test_real_records_fit_within_max_length() -> None:
    transformers = pytest.importorskip("transformers")
    path = Path(SMOKE_PATH)
    if not path.exists():
        pytest.skip("committed smoke fixture missing")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "microsoft/Phi-3-mini-128k-instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Phi-3 tokenizer not present in the local HuggingFace cache")
    dataset = build_text_dataset(load_records(path, limit=SMOKE_EXAMPLES), EOS)
    lengths = [
        len(tokenizer.encode(item[TEXT_FIELD], add_special_tokens=False))
        for item in dataset
    ]
    assert max(lengths) <= MAX_LENGTH
