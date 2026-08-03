from __future__ import annotations

from typing import Any

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

from src.utils.seed import DEFAULT_SEED, set_seed

BASE_MODEL = "microsoft/Phi-3-mini-128k-instruct"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"
LORA_TARGET_MODULES = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")

BNB_QUANT_TYPE = "nf4"
BNB_USE_DOUBLE_QUANT = True
COMPUTE_DTYPE = torch.float16

ATTN_IMPLEMENTATION = "eager"
PADDING_SIDE = "right"
MAX_LOAD_BYTES = 10 * 1024**3


def build_quantization_config(
    compute_dtype: torch.dtype = COMPUTE_DTYPE,
) -> transformers.BitsAndBytesConfig:
    return transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=BNB_QUANT_TYPE,
        bnb_4bit_use_double_quant=BNB_USE_DOUBLE_QUANT,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def build_lora_config() -> LoraConfig:
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGET_MODULES),
        bias=LORA_BIAS,
        task_type=LORA_TASK_TYPE,
    )


def load_tokenizer(model_name_or_path: str = BASE_MODEL) -> Any:
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.padding_side = PADDING_SIDE
    tokenizer.pad_token = tokenizer.unk_token
    return tokenizer


def load_base_model(
    model_name_or_path: str = BASE_MODEL,
    compute_dtype: torch.dtype = COMPUTE_DTYPE,
    device_map: str | dict[str, Any] = "auto",
) -> Any:
    return transformers.AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=build_quantization_config(compute_dtype),
        dtype=compute_dtype,
        attn_implementation=ATTN_IMPLEMENTATION,
        device_map=device_map,
    )


def attach_lora(
    model: Any,
    use_gradient_checkpointing: bool = True,
    seed: int = DEFAULT_SEED,
) -> PeftModel:
    set_seed(seed)
    if use_gradient_checkpointing:
        model.config.use_cache = False
    prepared = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=use_gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if use_gradient_checkpointing else None
        ),
    )
    return get_peft_model(prepared, build_lora_config())


def adapted_module_names(model: Any) -> set[str]:
    return {
        name.split(".")[-2]
        for name, _ in model.named_modules()
        if name.endswith(".lora_A")
    }


def expected_lora_param_count(config: Any, rank: int = LORA_R) -> int:
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    head_dim = hidden // config.num_attention_heads
    qkv_out = hidden + 2 * config.num_key_value_heads * head_dim
    per_layer = (
        rank * hidden
        + qkv_out * rank
        + rank * hidden
        + hidden * rank
        + rank * hidden
        + 2 * intermediate * rank
        + rank * intermediate
        + hidden * rank
    )
    return per_layer * config.num_hidden_layers


def trainable_parameter_summary(model: Any) -> dict[str, Any]:
    trainable = 0
    total = 0
    for parameter in model.parameters():
        count = parameter.numel()
        if parameter.__class__.__name__ == "Params4bit":
            count *= 2
        total += count
        if parameter.requires_grad:
            trainable += count
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": 100.0 * trainable / total,
        "adapted_modules": sorted(adapted_module_names(model)),
    }
