"""Pytest configuration and shared fixtures for qwen4-flash-qsa."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "cpu: pure CPU tests (no GPU or weights required)")
    config.addinivalue_line("markers", "kernel: CUDA/Triton Flash-QSA kernel tests")
    config.addinivalue_line("markers", "prefix: frozen L0..L15 prefix & PLE tests (GPU + Qwen4 weights)")
    config.addinivalue_line("markers", "engine: 24-layer R9 vs native HF/PEFT parity tests (H200 + Qwen4 weights)")


@pytest.fixture(scope="session")
def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    return torch.device("cuda:0")


@pytest.fixture(scope="session")
def qwen4_snapshot_dir() -> Path:
    env_dir = os.environ.get("QWEN4_SNAPSHOT_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p.is_dir():
            return p
    pytest.skip("Set QWEN4_SNAPSHOT_DIR to local Qwen/Qwen4-35B-A3B snapshot to run weight-backed tests")
