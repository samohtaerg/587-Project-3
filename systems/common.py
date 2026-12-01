"""Shared helpers: model configs, timing, JSON-lines result logging."""

from __future__ import annotations

import json
import math
import os
import platform
from contextlib import nullcontext

import torch

MODEL_CONFIGS = {
    # Table 1 of the handout
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
}

VOCAB_SIZE = 10_000
BATCH_SIZE = 4


def nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


def autocast_ctx(mixed: str | None):
    """`mixed` in {None, "bf16", "fp16"}."""
    if mixed is None:
        return nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[mixed]
    return torch.autocast(device_type="cuda", dtype=dtype)


def mean_std(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1)
    return m, math.sqrt(var)


def env_info() -> dict:
    return {"torch": torch.__version__, "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0)}


def append_jsonl(path: str | None, record: dict) -> None:
    print(json.dumps(record))
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
