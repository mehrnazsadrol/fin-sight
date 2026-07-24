from __future__ import annotations

import random

import numpy as np
import torch

from src.utils.seed import DEFAULT_SEED, set_seed


def test_seeded_torch_tensors_equal() -> None:
    set_seed(DEFAULT_SEED)
    first = torch.rand(4, 4)
    set_seed(DEFAULT_SEED)
    second = torch.rand(4, 4)
    assert torch.equal(first, second)


def test_seeded_python_random_equal() -> None:
    set_seed(DEFAULT_SEED)
    first = [random.random() for _ in range(5)]
    set_seed(DEFAULT_SEED)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_seeded_numpy_equal() -> None:
    set_seed(DEFAULT_SEED)
    first = np.random.rand(5)
    set_seed(DEFAULT_SEED)
    second = np.random.rand(5)
    assert np.array_equal(first, second)


def test_different_seeds_differ() -> None:
    set_seed(1)
    first = torch.rand(4, 4)
    set_seed(2)
    second = torch.rand(4, 4)
    assert not torch.equal(first, second)


def test_cudnn_flags_set() -> None:
    set_seed(DEFAULT_SEED)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
