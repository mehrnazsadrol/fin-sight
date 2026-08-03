from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model

from src.train.qlora import (
    BASE_MODEL,
    COMPUTE_DTYPE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    adapted_module_names,
    attach_lora,
    build_lora_config,
    build_quantization_config,
    expected_lora_param_count,
    load_tokenizer,
    trainable_parameter_summary,
)

LEGACY_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


FIXTURE_CONFIG_DIR = Path(__file__).parent / "fixtures" / "phi3_mini_128k"


def _full_config() -> transformers.PretrainedConfig:
    return transformers.AutoConfig.from_pretrained(FIXTURE_CONFIG_DIR)


def _tiny_config() -> transformers.PretrainedConfig:
    config = _full_config()
    config.num_hidden_layers = 2
    config.num_attention_heads = 2
    config.num_key_value_heads = 2
    config.hidden_size = 192
    config.intermediate_size = 256
    return config


def _tiny_model() -> torch.nn.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return transformers.AutoModelForCausalLM.from_config(_tiny_config())


def test_vendored_config_matches_upstream() -> None:
    try:
        upstream = transformers.AutoConfig.from_pretrained(
            BASE_MODEL, local_files_only=True
        )
    except OSError:
        pytest.skip("Phi-3 config not present in the local HuggingFace cache")
    fixture = _full_config()
    for field in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
    ):
        assert getattr(fixture, field) == getattr(upstream, field)


def test_lora_config_matches_baseline_hyperparameters() -> None:
    config = build_lora_config()
    assert config.r == 16
    assert config.lora_alpha == 32
    assert config.lora_dropout == 0.05
    assert config.task_type == "CAUSAL_LM"
    assert config.bias == "none"
    assert set(config.target_modules) == set(LORA_TARGET_MODULES)


def test_quantization_config_is_nf4_double_quant() -> None:
    config = build_quantization_config()
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    assert config.bnb_4bit_compute_dtype == COMPUTE_DTYPE


def test_compute_dtype_is_t4_supported() -> None:
    assert COMPUTE_DTYPE is torch.float16


def test_phi3_exposes_only_fused_projections() -> None:
    model = _tiny_model()
    linear_names = {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    assert {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"} <= linear_names
    assert not linear_names & {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}


def test_adapters_attach_to_every_targeted_module() -> None:
    model = get_peft_model(_tiny_model(), build_lora_config())
    assert adapted_module_names(model) == set(LORA_TARGET_MODULES)


def test_legacy_target_modules_silently_under_attach() -> None:
    config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LEGACY_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(_tiny_model(), config)
    assert adapted_module_names(model) == {"o_proj", "down_proj"}


def test_adapted_module_names_ignores_adapter_name() -> None:
    model = get_peft_model(_tiny_model(), build_lora_config(), adapter_name="custom")
    assert adapted_module_names(model) == set(LORA_TARGET_MODULES)


def test_expected_lora_param_count_matches_attached_model() -> None:
    model = get_peft_model(_tiny_model(), build_lora_config())
    summary = trainable_parameter_summary(model)
    assert summary["trainable_params"] == expected_lora_param_count(_tiny_config())


def test_expected_lora_param_count_at_full_scale() -> None:
    assert expected_lora_param_count(_full_config()) == 25_165_824


def test_attach_lora_is_deterministic_under_seed() -> None:
    first = attach_lora(_tiny_model(), use_gradient_checkpointing=False, seed=42)
    second = attach_lora(_tiny_model(), use_gradient_checkpointing=False, seed=42)
    first_weights = dict(first.named_parameters())
    for name, parameter in second.named_parameters():
        if "lora_A" in name:
            assert torch.equal(parameter, first_weights[name])


def test_attach_lora_disables_cache_with_gradient_checkpointing() -> None:
    model = attach_lora(_tiny_model(), use_gradient_checkpointing=True)
    assert model.config.use_cache is False


def test_attach_lora_freezes_everything_except_adapters() -> None:
    model = attach_lora(_tiny_model(), use_gradient_checkpointing=False)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert "lora_" in name


def test_tokenizer_pads_right_with_pad_distinct_from_eos() -> None:
    try:
        tokenizer = load_tokenizer()
    except OSError:
        pytest.skip("Phi-3 tokenizer not present in the local HuggingFace cache")
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token is not None
    assert tokenizer.pad_token_id != tokenizer.eos_token_id


def test_tokenizer_pads_without_warnings() -> None:
    try:
        tokenizer = load_tokenizer()
    except OSError:
        pytest.skip("Phi-3 tokenizer not present in the local HuggingFace cache")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        batch = tokenizer(["short", "a much longer sequence of tokens"], padding=True)
    assert len(batch["input_ids"][0]) == len(batch["input_ids"][1])
