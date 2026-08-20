from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.train.qlora import BASE_MODEL, load_base_model, load_tokenizer

ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"


def assert_adapter_dir(adapter_dir: str | Path) -> Path:
    path = Path(adapter_dir)
    missing = [
        name
        for name in (ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE)
        if not (path / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{path} is not a saved LoRA adapter directory; missing {missing}"
        )
    return path


def adapter_sha256(adapter_dir: str | Path) -> str:
    path = assert_adapter_dir(adapter_dir)
    digest = hashlib.sha256()
    digest.update((path / ADAPTER_CONFIG_FILE).read_bytes())
    digest.update((path / ADAPTER_WEIGHTS_FILE).read_bytes())
    return digest.hexdigest()


def adapter_run_meta(adapter_dir: str | Path) -> dict[str, str]:
    return {
        "adapter_path": str(adapter_dir),
        "adapter_sha256": adapter_sha256(adapter_dir),
        "base_model": BASE_MODEL,
        "quantization": "bnb-4bit-nf4-double-quant",
    }


def load_adapter_model(adapter_dir: str | Path) -> tuple[Any, Any]:
    from peft import PeftModel

    path = assert_adapter_dir(adapter_dir)
    model = PeftModel.from_pretrained(load_base_model(), str(path))
    model.eval()
    return model, load_tokenizer()
