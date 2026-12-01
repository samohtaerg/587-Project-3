"""§1.3 flash_benchmarking: FlashAttention-2 (Triton) vs. regular PyTorch attention.

Batch size 1, causal masking, sequence length 2^7 ... 2^16, head dimension 2^4 ... 2^7,
precision bf16 and fp32. Latencies from triton.testing.do_bench (mean, in ms).

Implementations
    pytorch      basics.model.scaled_dot_product_attention with a causal mask (materialises N x N)
    triton       Triton forward kernel + compiled PyTorch backward (the handout's flash_backward)
    triton_full  Triton forward kernel + Triton backward kernels

    uv run python -m systems.bench_flash --out results/flash.jsonl
"""

from __future__ import annotations

import argparse
import gc
import itertools
import os

import torch
import triton

from basics.model import scaled_dot_product_attention

from .common import append_jsonl, env_info, is_oom
from .flash_attention import FlashAttentionTriton, FlashAttentionTritonFull

SEQ_LENS = [2**p for p in range(7, 17)]
D_MODELS = [16, 32, 64, 128]
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def make_impl(name: str, n: int, device: str):
    if name == "pytorch":
        idx = torch.arange(n, device=device)
        mask = idx[:, None] >= idx[None, :]
        return lambda q, k, v: scaled_dot_product_attention(q, k, v, mask=mask)
    if name == "triton":
        return lambda q, k, v: FlashAttentionTriton.apply(q, k, v, True)
    if name == "triton_full":
        return lambda q, k, v: FlashAttentionTritonFull.apply(q, k, v, True)
    raise ValueError(name)


def bench_one(impl: str, n: int, d: int, dtype: torch.dtype, warmup: int, rep: int, res: dict) -> dict:
    """Fills `res` as it goes, so a configuration whose backward OOMs still reports its forward."""
    device = "cuda"
    q, k, v = (torch.randn(1, n, d, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    do = torch.randn(1, n, d, device=device, dtype=dtype)
    fn = make_impl(impl, n, device)

    def fwd():
        with torch.no_grad():
            return fn(q, k, v)

    res["fwd_ms"] = triton.testing.do_bench(fwd, warmup=warmup, rep=rep)

    out = fn(q, k, v)  # one graph, reused by every backward call

    def bwd():
        out.backward(do, retain_graph=True)

    res["bwd_ms"] = triton.testing.do_bench(bwd, warmup=warmup, rep=rep, grad_to_none=[q, k, v])
    del out

    def fwd_bwd():
        fn(q, k, v).backward(do)

    res["fwd_bwd_ms"] = triton.testing.do_bench(fwd_bwd, warmup=warmup, rep=rep, grad_to_none=[q, k, v])
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--impl", nargs="+", default=["pytorch", "triton", "triton_full"])
    p.add_argument("--seq-lens", nargs="+", type=int, default=SEQ_LENS)
    p.add_argument("--d-models", nargs="+", type=int, default=D_MODELS)
    p.add_argument("--dtypes", nargs="+", default=list(DTYPES))
    p.add_argument("--warmup", type=int, default=25, help="do_bench warmup (ms)")
    p.add_argument("--rep", type=int, default=100, help="do_bench repetition time (ms)")
    p.add_argument("--out", default="results/flash.jsonl")
    args = p.parse_args(argv)
    assert torch.cuda.is_available(), "this benchmark needs a GPU"
    torch._dynamo.config.cache_size_limit = 256
    if os.path.exists(args.out):
        os.remove(args.out)

    for dname, d, n, impl in itertools.product(args.dtypes, args.d_models, args.seq_lens, args.impl):
        rec = dict(impl=impl, dtype=dname, d_model=d, seq_len=n, batch=1, causal=True, **env_info())
        try:
            bench_one(impl, n, d, DTYPES[dname], args.warmup, args.rep, rec)
            rec["status"] = "ok"
        except Exception as err:
            if not is_oom(err):
                rec["status"] = f"error: {type(err).__name__}: {str(err)[:200]}"
            else:
                rec["status"] = "OOM"
        gc.collect()
        torch.cuda.empty_cache()
        append_jsonl(args.out, rec)


if __name__ == "__main__":
    main()
