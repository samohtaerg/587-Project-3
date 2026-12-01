"""Shared helpers: model configs, timing, JSON-lines result logging."""

from __future__ import annotations

import json
import math
import os
import platform
from contextlib import contextmanager, nullcontext

import torch

MODEL_CONFIGS = {
    # Table 1 of the handout
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    # a tiny config for smoke tests on CPU
    "tiny": dict(d_model=64, d_ff=128, num_layers=2, num_heads=4),
}

VOCAB_SIZE = 10_000
BATCH_SIZE = 4


def sync(device: str | torch.device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def nvtx_range(name: str, enabled: bool):
    if enabled and torch.cuda.is_available():
        return torch.cuda.nvtx.range(name)
    return nullcontext()


def autocast_ctx(device: str, mixed: str | None):
    """`mixed` in {None, "none", "bf16", "fp16"}."""
    if mixed in (None, "none"):
        return nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[mixed]
    return torch.autocast(device_type=torch.device(device).type, dtype=dtype)


def mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    if len(xs) == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(var)


def env_info() -> dict:
    info = {"torch": torch.__version__, "python": platform.python_version()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def append_jsonl(path: str | None, record: dict) -> None:
    print(json.dumps(record))
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")


def is_oom(err: BaseException) -> bool:
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    msg = str(err).lower()
    return "out of memory" in msg or "outofmemory" in msg


@contextmanager
def free_cuda():
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
