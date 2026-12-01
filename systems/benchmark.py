"""End-to-end benchmarking / profiling of the basics Transformer LM.

Examples
--------
    uv run python -m systems.benchmark --size small --context-length 512 --mode forward_backward
    uv run python -m systems.benchmark --size medium --mode train_step --mixed bf16
    uv run python -m systems.benchmark --size small --mode forward --memory-snapshot results/mem/fwd_512.pickle
    uv run nsys profile -o result python -m systems.benchmark --size small --nvtx --annotate-attention

Modes
-----
forward           forward pass only, under torch.no_grad() (inference) unless --forward-with-grad
forward_backward  forward + loss + backward; forward and backward are timed separately
train_step        forward + loss + backward + AdamW step; each phase timed separately

Every step ends with torch.cuda.synchronize(), and each timed phase is bracketed by a synchronize,
so the measured wall-clock time covers the GPU work launched in that phase. The closing synchronize
sits inside the phase's NVTX range, so in nsys the range length equals the timed phase.
"""

from __future__ import annotations

import argparse
import timeit
from contextlib import nullcontext

import torch

from basics.model import BasicsTransformerLM
from basics.nn_utils import cross_entropy
from basics.optimizer import AdamW

from .common import (
    BATCH_SIZE,
    MODEL_CONFIGS,
    VOCAB_SIZE,
    append_jsonl,
    autocast_ctx,
    env_info,
    mean_std,
    nvtx_range,
)


def build_model(size: str, context_length: int) -> BasicsTransformerLM:
    cfg = MODEL_CONFIGS[size]
    model = BasicsTransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=context_length,
        rope_theta=10000.0,
        **cfg,
    )
    return model.cuda()


def random_batch(batch_size: int, context_length: int):
    x = torch.randint(0, VOCAB_SIZE, (batch_size, context_length), device="cuda")
    y = torch.randint(0, VOCAB_SIZE, (batch_size, context_length), device="cuda")
    return x, y


def run_step(model, optimizer, x, y, mode: str, mixed: str | None, nvtx: bool, forward_with_grad: bool):
    """One step. Returns a dict of phase timings in milliseconds."""
    t = {}
    clock = timeit.default_timer

    if mode == "forward":
        grad_ctx = nullcontext() if forward_with_grad else torch.no_grad()
        torch.cuda.synchronize()
        t0 = clock()
        with grad_ctx, nvtx_range("forward", nvtx), autocast_ctx(mixed):
            logits = model(x)
            torch.cuda.synchronize()
        t["fwd_ms"] = (clock() - t0) * 1e3
        t["step_ms"] = t["fwd_ms"]
        return t

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    t0 = clock()
    with nvtx_range("forward", nvtx), autocast_ctx(mixed):
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
        torch.cuda.synchronize()
    t1 = clock()
    with nvtx_range("backward", nvtx):
        loss.backward()
        torch.cuda.synchronize()
    t2 = clock()
    t["fwd_ms"] = (t1 - t0) * 1e3
    t["bwd_ms"] = (t2 - t1) * 1e3

    if mode == "train_step":
        with nvtx_range("optimizer_step", nvtx):
            optimizer.step()
            torch.cuda.synchronize()
        t3 = clock()
        t["opt_ms"] = (t3 - t2) * 1e3
        t["step_ms"] = (t3 - t0) * 1e3
    else:
        t["step_ms"] = (t2 - t0) * 1e3
    return t


def benchmark(args) -> dict:
    torch.manual_seed(0)
    if args.annotate_attention:
        from . import annotated_attention

        annotated_attention.install()

    record = dict(
        size=args.size,
        context_length=args.context_length,
        batch_size=args.batch_size,
        mode=args.mode,
        mixed=args.mixed,
        compiled=args.compile,
        warmup=args.warmup,
        steps=args.steps,
        tag=args.tag,
        **env_info(),
    )

    try:
        model = build_model(args.size, args.context_length)
        if args.compile:
            model = torch.compile(model)
        optimizer = AdamW(model.parameters(), lr=1e-3) if args.mode == "train_step" else None
        x, y = random_batch(args.batch_size, args.context_length)

        with nvtx_range("warmup", args.nvtx):
            for _ in range(args.warmup):
                run_step(model, optimizer, x, y, args.mode, args.mixed, args.nvtx, args.forward_with_grad)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        if args.memory_snapshot:
            torch.cuda.memory._record_memory_history(max_entries=1_000_000)

        timings = []
        with nvtx_range("measure", args.nvtx):
            for i in range(args.steps):
                with nvtx_range(f"step_{i}", args.nvtx):
                    timings.append(
                        run_step(model, optimizer, x, y, args.mode, args.mixed, args.nvtx, args.forward_with_grad)
                    )
        torch.cuda.synchronize()

        record["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        if args.memory_snapshot:
            torch.cuda.memory._dump_snapshot(args.memory_snapshot)
            torch.cuda.memory._record_memory_history(enabled=None)
            record["memory_snapshot"] = args.memory_snapshot

        for key in ("fwd_ms", "bwd_ms", "opt_ms", "step_ms"):
            vals = [t[key] for t in timings if key in t]
            if vals:
                m, s = mean_std(vals)
                record[key] = m
                record[key.replace("_ms", "_std_ms")] = s
                record[key.replace("_ms", "_all_ms")] = vals
        record["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        record["status"] = "OOM"

    append_jsonl(args.output, record)
    return record


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="small", choices=sorted(MODEL_CONFIGS))
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--mode", default="forward_backward", choices=["forward", "forward_backward", "train_step"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--mixed", default="none", choices=["none", "bf16", "fp16"], help="autocast dtype")
    p.add_argument("--compile", action="store_true", help="torch.compile the whole model")
    p.add_argument("--nvtx", action="store_true", help="emit NVTX ranges (warmup/measure/forward/backward/...)")
    p.add_argument("--annotate-attention", action="store_true", help="NVTX ranges inside attention")
    p.add_argument("--forward-with-grad", action="store_true", help="in forward mode, keep autograd on")
    p.add_argument("--memory-snapshot", default=None, help="path of a memory_viz pickle to dump")
    p.add_argument("--output", default=None, help="append the result as one JSON line to this file")
    p.add_argument("--tag", default="", help="free-form label stored with the result")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.mixed == "none":
        args.mixed = None
    benchmark(args)


if __name__ == "__main__":
    main()
