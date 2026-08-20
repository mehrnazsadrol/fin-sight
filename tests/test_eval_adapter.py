from __future__ import annotations

import pytest

from src.eval.adapter import (
    ADAPTER_CONFIG_FILE,
    ADAPTER_WEIGHTS_FILE,
    adapter_run_meta,
    adapter_sha256,
    assert_adapter_dir,
)
from src.train.qlora import BASE_MODEL


def make_adapter_dir(tmp_path, weights=b"weights"):
    adapter_dir = tmp_path / "best"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / ADAPTER_CONFIG_FILE).write_bytes(b'{"r": 16}')
    (adapter_dir / ADAPTER_WEIGHTS_FILE).write_bytes(weights)
    return adapter_dir


def test_assert_adapter_dir_accepts_complete_dir(tmp_path):
    adapter_dir = make_adapter_dir(tmp_path)
    assert assert_adapter_dir(adapter_dir) == adapter_dir


def test_assert_adapter_dir_rejects_missing_files(tmp_path):
    adapter_dir = make_adapter_dir(tmp_path)
    (adapter_dir / ADAPTER_WEIGHTS_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=ADAPTER_WEIGHTS_FILE):
        assert_adapter_dir(adapter_dir)
    with pytest.raises(FileNotFoundError):
        assert_adapter_dir(tmp_path / "nonexistent")


def test_adapter_sha256_is_deterministic_and_content_sensitive(tmp_path):
    first = adapter_sha256(make_adapter_dir(tmp_path / "a"))
    second = adapter_sha256(make_adapter_dir(tmp_path / "b"))
    changed = adapter_sha256(make_adapter_dir(tmp_path / "c", weights=b"other"))
    assert first == second
    assert first != changed
    assert len(first) == 64


def test_adapter_run_meta_fields(tmp_path):
    adapter_dir = make_adapter_dir(tmp_path)
    meta = adapter_run_meta(adapter_dir)
    assert meta["adapter_path"] == str(adapter_dir)
    assert meta["adapter_sha256"] == adapter_sha256(adapter_dir)
    assert meta["base_model"] == BASE_MODEL
    assert meta["quantization"] == "bnb-4bit-nf4-double-quant"
