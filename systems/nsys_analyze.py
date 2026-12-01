"""§1.1.4: summarise Nsight Systems profiles with NVTX filtering, straight from the exported SQLite.

    nsys export --type sqlite -o results/nsys/small_512.sqlite results/nsys/small_512.nsys-rep
    uv run python -m systems.nsys_analyze results/nsys/*.sqlite --out results/nsys/summary.json

A kernel is attributed to an NVTX range when the CUDA runtime call that launched it starts inside
that range (kernels run asynchronously, so their GPU timestamps can fall after the range closes).
Only ranges inside the "measure" range are used, which drops the warm-up steps.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import sqlite3
from collections import defaultdict

PHASES = ["forward", "backward", "optimizer_step"]
ATTN_RANGES = ["computing attention scores", "computing softmax", "final matmul", "scaled dot product attention"]
MATMUL_PAT = re.compile(r"gemm|sgemm|hgemm|cutlass|xmma|cublas|matmul|wgmma|_mma_", re.I)


GENERIC = {"gpu_kernel_impl", "gpu_kernel_impl_nocast", "launch_kernel", "launch_vectorized_kernel",
           "gpu_kernel", "gpu_kernel_with_scalars", "opmath_gpu_kernel_with_scalars", "opmath_symmetric_gpu_kernel_with_scalars"}


def kernel_label(short: str, dem: str) -> str:
    """Short kernel name, plus the op it computes for PyTorch's generic elementwise/reduction kernels."""
    if MATMUL_PAT.search(short):
        return short
    if MATMUL_PAT.search(dem):
        # e.g. "void cutlass::Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nt_align1>(T1::Params)"
        inner = re.search(r"<\s*(\w*gemm\w*)", dem, re.I).group(1)
        return f"{short}<{inner}>"
    # elementwise / reduction kernels: append the most specific functor that says which op it is
    hits = re.findall(r"([A-Za-z0-9_]*(?:_kernel_cuda|_kernel_impl|Functor_[a-z]+|Functor|Ops|_functor|_kernel))", dem)
    hits = [h for h in hits if h != short and h not in GENERIC]
    pref = [h for h in hits if h.endswith(("_kernel_cuda", "Functor", "_functor", "Ops"))]
    wrappers = {"BinaryFunctor", "AUnaryFunctor", "BUnaryFunctor", "UnaryFunctor"}
    inner = [h for h in pref if h not in wrappers]
    pick = (inner[-1:] or pref[-1:] or hits[:1] or [None])[0]  # the innermost op is named last
    return f"{short} [{pick}]" if pick else short


def is_matmul(label: str) -> bool:
    return bool(MATMUL_PAT.search(label))


def load(path: str):
    """NVTX ranges (start, end, name) and kernels (launch time, start, end, label), from an nsys SQLite export."""
    con = sqlite3.connect(path)
    strings = dict(con.execute("SELECT id, value FROM StringIds"))
    ranges = [
        (start, end, text if text is not None else strings[text_id])
        for start, end, text, text_id in con.execute(
            "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end > start"
        )
    ]
    launch = dict(con.execute("SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME"))
    kernels = sorted(
        # kernels launched through the driver API (cuBLAS, Triton) have no runtime row: use their start
        (launch.get(corr, start), start, end, kernel_label(strings[short], strings[dem]))
        for start, end, corr, short, dem in con.execute(
            "SELECT start, end, correlationId, shortName, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL"
        )
    )
    con.close()
    return ranges, kernels


def kernels_in(ranges_sel, kernels, kernel_starts):
    out = []
    for rs, re_, _ in ranges_sel:
        lo = bisect.bisect_left(kernel_starts, rs)
        hi = bisect.bisect_right(kernel_starts, re_)
        out.extend(kernels[lo:hi])
    return out


def summarize_kernels(ks, n_steps: int, top: int = 12) -> dict:
    by = defaultdict(lambda: [0.0, 0])
    total = 0.0
    for _launch, s, e, label in ks:
        dur = (e - s) / 1e6  # ms
        by[label][0] += dur
        by[label][1] += 1
        total += dur
    rows = sorted(by.items(), key=lambda kv: -kv[1][0])
    mm = sum(v[0] for k, v in by.items() if is_matmul(k))
    return dict(
        gpu_ms_per_step=total / n_steps,
        matmul_fraction=mm / total,
        top=[
            dict(kernel=k, ms_per_step=v[0] / n_steps, calls_per_step=v[1] / n_steps,
                 pct=100 * v[0] / total, matmul=is_matmul(k))
            for k, v in rows[:top]
        ],
        non_matmul_top=[
            dict(kernel=k, ms_per_step=v[0] / n_steps, pct=100 * v[0] / total)
            for k, v in rows if not is_matmul(k)
        ][:8],
    )


def analyze(path: str) -> dict:
    ranges, kernels = load(path)
    kernel_starts = [k[0] for k in kernels]
    m0, m1 = next((r[0], r[1]) for r in ranges if r[2] == "measure")
    ranges = [r for r in ranges if m0 <= r[0] and r[1] <= m1]  # drop the warm-up steps
    res = dict(profile=os.path.basename(path), phases={})

    n_steps = sum(1 for r in ranges if r[2] == "forward")
    res["steps"] = n_steps
    all_ks = []
    for ph in PHASES:
        sel = [r for r in ranges if r[2] == ph]
        ks = kernels_in(sel, kernels, kernel_starts)
        all_ks.extend(ks)
        s = summarize_kernels(ks, len(sel))
        s["cpu_wall_ms_per_step"] = sum((r[1] - r[0]) for r in sel) / len(sel) / 1e6
        res["phases"][ph] = s
    fwd_bwd = kernels_in([r for r in ranges if r[2] in ("forward", "backward")], kernels, kernel_starts)
    res["forward_backward"] = summarize_kernels(fwd_bwd, n_steps)
    res["train_step"] = summarize_kernels(all_ks, n_steps)

    res["attention"] = {}
    for name in ATTN_RANGES:
        sel = [r for r in ranges if r[2] == name]
        ks = kernels_in(sel, kernels, kernel_starts)
        res["attention"][name] = dict(
            gpu_ms_per_step=sum((e - s) for _l, s, e, _n in ks) / 1e6 / n_steps,
            calls_per_step=len(sel) / n_steps,
        )
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("sqlite", nargs="+")
    p.add_argument("--out", default="results/nsys/summary.json")
    args = p.parse_args(argv)
    out = [analyze(path) for path in args.sqlite]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
