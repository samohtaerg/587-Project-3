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


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(con, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


GENERIC = {"gpu_kernel_impl", "gpu_kernel_impl_nocast", "launch_kernel", "launch_vectorized_kernel",
           "gpu_kernel", "gpu_kernel_with_scalars", "opmath_gpu_kernel_with_scalars", "opmath_symmetric_gpu_kernel_with_scalars"}


def kernel_label(short: str | None, demangled: str | None) -> str:
    short = short or ""
    dem = demangled or short
    if MATMUL_PAT.search(short):
        return short
    if MATMUL_PAT.search(dem):  # noqa: SIM102
        # e.g. "void cutlass::Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nt_align1>(T1::Params)"
        m = re.search(r"<\s*([A-Za-z0-9_]*(?:gemm|GEMM|Gemm)[A-Za-z0-9_]*)", dem)
        inner = m.group(1) if m else "gemm"
        return f"{short or 'kernel'}<{inner}>"
    # elementwise / reduction kernels: append the most specific functor that says which op it is
    hits = re.findall(r"([A-Za-z0-9_]*(?:_kernel_cuda|_kernel_impl|Functor_[a-z]+|Functor|Ops|_functor|_kernel))", dem)
    hits = [h for h in hits if h != short and h not in GENERIC]
    pref = [h for h in hits if h.endswith(("_kernel_cuda", "Functor", "_functor", "Ops"))]
    wrappers = {"BinaryFunctor", "AUnaryFunctor", "BUnaryFunctor", "UnaryFunctor"}
    inner = [h for h in pref if h not in wrappers]
    pick = (inner[-1:] or pref[-1:] or hits[:1] or [None])[0]  # the innermost op is named last
    tag = f" [{pick}]" if pick else ""
    return (short or dem[:80]) + tag


def is_matmul(label: str) -> bool:
    return bool(MATMUL_PAT.search(label))


def load(path: str):
    con = sqlite3.connect(path)
    tabs = _tables(con)
    strings = dict(con.execute("SELECT id, value FROM StringIds")) if "StringIds" in tabs else {}

    # NVTX ranges
    ncols = _columns(con, "NVTX_EVENTS")
    text_expr = "text" if "text" in ncols else "NULL"
    textid_expr = "textId" if "textId" in ncols else "NULL"
    ranges = []
    for start, end, text, text_id in con.execute(
        f"SELECT start, end, {text_expr}, {textid_expr} FROM NVTX_EVENTS WHERE end IS NOT NULL AND end > start"
    ):
        name = text if text is not None else strings.get(text_id)
        if name is not None:
            ranges.append((start, end, name))

    # runtime launches: correlationId -> CPU start time
    launch = dict(con.execute("SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME"))

    kcols = _columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
    short_col = "shortName" if "shortName" in kcols else "NULL"
    dem_col = "demangledName" if "demangledName" in kcols else ("mangledName" if "mangledName" in kcols else "NULL")
    kernels = []
    for start, end, corr, short, dem in con.execute(
        f"SELECT start, end, correlationId, {short_col}, {dem_col} FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        s = strings.get(short, short) if isinstance(short, int) else short
        d = strings.get(dem, dem) if isinstance(dem, int) else dem
        kernels.append((launch.get(corr, start), start, end, kernel_label(s, d)))
    kernels.sort()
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
        gpu_ms_per_step=total / max(n_steps, 1),
        matmul_fraction=mm / total if total else float("nan"),
        top=[
            dict(kernel=k, ms_per_step=v[0] / max(n_steps, 1), calls_per_step=v[1] / max(n_steps, 1),
                 pct=100 * v[0] / total if total else 0.0, matmul=is_matmul(k))
            for k, v in rows[:top]
        ],
        non_matmul_top=[
            dict(kernel=k, ms_per_step=v[0] / max(n_steps, 1), pct=100 * v[0] / total if total else 0.0)
            for k, v in rows if not is_matmul(k)
        ][:8],
    )


def analyze(path: str) -> dict:
    ranges, kernels = load(path)
    kernel_starts = [k[0] for k in kernels]
    measure = [r for r in ranges if r[2] == "measure"]
    if measure:
        m0, m1 = min(r[0] for r in measure), max(r[1] for r in measure)
        ranges = [r for r in ranges if m0 <= r[0] and r[1] <= m1]
    res = dict(profile=os.path.basename(path), phases={})

    n_steps = sum(1 for r in ranges if r[2] == "forward") or 1
    res["steps"] = n_steps
    all_ks = []
    for ph in PHASES:
        sel = [r for r in ranges if r[2] == ph]
        if not sel:
            continue
        ks = kernels_in(sel, kernels, kernel_starts)
        all_ks.extend(ks)
        s = summarize_kernels(ks, len(sel))
        s["cpu_wall_ms_per_step"] = sum((r[1] - r[0]) for r in sel) / len(sel) / 1e6
        res["phases"][ph] = s
    if "forward" in res["phases"] and "backward" in res["phases"]:
        fb = [k for k in all_ks]  # forward + backward (+ optimizer if present)
        fb_only = kernels_in([r for r in ranges if r[2] in ("forward", "backward")], kernels, kernel_starts)
        res["forward_backward"] = summarize_kernels(fb_only, n_steps)
        res["train_step"] = summarize_kernels(fb, n_steps)

    attn = {}
    for name in ATTN_RANGES:
        sel = [r for r in ranges if r[2] == name]
        if sel:
            ks = kernels_in(sel, kernels, kernel_starts)
            attn[name] = dict(
                gpu_ms_per_step=sum((e - s) for _l, s, e, _n in ks) / 1e6 / n_steps,
                calls_per_step=len(sel) / n_steps,
            )
    res["attention"] = attn
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("sqlite", nargs="+")
    p.add_argument("--out", default="results/nsys/summary.json")
    args = p.parse_args(argv)
    out = []
    for path in args.sqlite:
        try:
            out.append(analyze(path))
            print("analyzed", path)
        except Exception as err:
            print(f"failed on {path}: {type(err).__name__}: {err}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
