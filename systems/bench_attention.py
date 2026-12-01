"""§1.2.1 pytorch_attention and §1.3 torch_compile (a).

Batch 8, a single head, head dimension d in {16,32,64,128}, sequence length N in
{256,1024,4096,8192,16384}. For each configuration: time 100 forward passes, record the memory
in use right before the backward pass starts, then time 100 backward passes.

    uv run python -m systems.bench_attention --impl eager compiled --out results/attention.jsonl
"""

from __future__ import annotations

import argparse
import gc
import itertools
import os
import timeit

import torch

from basics.model import scaled_dot_product_attention

from .common import append_jsonl, env_info, is_oom, mean_std

D_MODELS = [16, 32, 64, 128]
# the handout's grid, plus 32768 to locate the out-of-memory point on a 141 GB H200
SEQ_LENS = [256, 1024, 4096, 8192, 16384, 32768]
BATCH = 8


def attention_fn(impl: str):
    if impl == "eager":
        return scaled_dot_product_attention
    if impl == "compiled":
        # one specialised graph per shape; raise the recompile limit so no shape falls back to eager
        torch._dynamo.config.cache_size_limit = 64
        return torch.compile(scaled_dot_product_attention, dynamic=False)
    raise ValueError(impl)


def bench_one(fn, d: int, n: int, n_iters: int, n_warmup: int, device: str) -> dict:
    q, k, v = (torch.randn(BATCH, n, d, device=device, requires_grad=True) for _ in range(3))
    dout = torch.randn(BATCH, n, d, device=device)
    clock = timeit.default_timer

    # Warm up both modes that are timed: torch.compile builds a separate graph for no_grad,
    # and that compilation must not land inside the timed forward passes.
    for _ in range(n_warmup):
        with torch.no_grad():
            fn(q, k, v)
        out = fn(q, k, v)
        out.backward(dout)
        q.grad = k.grad = v.grad = None
    torch.cuda.synchronize()

    fwd = []
    with torch.no_grad():
        for _ in range(n_iters):
            t0 = clock()
            fn(q, k, v)
            torch.cuda.synchronize()
            fwd.append((clock() - t0) * 1e3)

    bwd, mem_before_bwd = [], None
    for i in range(n_iters):
        out = fn(q, k, v)
        torch.cuda.synchronize()
        if i == 0:
            mem_before_bwd = torch.cuda.memory_allocated() / 1024**2
        t0 = clock()
        out.backward(dout)
        torch.cuda.synchronize()
        bwd.append((clock() - t0) * 1e3)
        q.grad = k.grad = v.grad = None
        del out

    fm, fs = mean_std(fwd)
    bm, bs = mean_std(bwd)
    return dict(fwd_ms=fm, fwd_std_ms=fs, bwd_ms=bm, bwd_std_ms=bs, mem_before_bwd_mb=mem_before_bwd)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--impl", nargs="+", default=["eager", "compiled"])
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", default="results/attention.jsonl")
    args = p.parse_args(argv)
    assert torch.cuda.is_available(), "this benchmark needs a GPU"
    if os.path.exists(args.out):
        os.remove(args.out)

    for impl in args.impl:
        torch._dynamo.reset()
        fn = attention_fn(impl)
        for d, n in itertools.product(D_MODELS, SEQ_LENS):
            rec = dict(impl=impl, d_model=d, seq_len=n, batch=BATCH, **env_info())
            try:
                rec.update(bench_one(fn, d, n, args.iters, args.warmup, "cuda"))
                rec["status"] = "ok"
            except Exception as err:
                if not is_oom(err):
                    raise
                rec["status"] = "OOM"
            gc.collect()
            torch.cuda.empty_cache()
            append_jsonl(args.out, rec)


if __name__ == "__main__":
    main()
