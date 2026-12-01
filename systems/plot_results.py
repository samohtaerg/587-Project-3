"""Result figures for the write-up (matplotlib, Bauhaus palette).

    uv run python -m systems.plot_results --results results --out results/figures
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .make_tables import find, ok, read_jsonl  # noqa: E402

RED, BLUE, YELLOW, BLACK = "#D62828", "#1D3F91", "#F2B705", "#111111"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)


def flash_figure(res: str, out: str):
    rows = read_jsonl(os.path.join(res, "flash.jsonl"))
    if not rows:
        return
    impls = [("pytorch", "PyTorch", BLACK, "o"), ("triton", "FA2, compiled bwd", BLUE, "s"),
             ("triton_full", "FA2, Triton bwd", RED, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, dtype in zip(axes, ["bf16", "fp32"]):
        for impl, lab, col, mk in impls:
            pts = [(r["seq_len"], r["fwd_bwd_ms"]) for r in rows
                   if r["impl"] == impl and r["dtype"] == dtype and r["d_model"] == 64 and r.get("fwd_bwd_ms")]
            if pts:
                pts.sort()
                ax.plot(*zip(*pts), marker=mk, color=col, lw=1.5, ms=4)
                ax.annotate(lab, pts[-1], textcoords="offset points", xytext=(4, 0), fontsize=7, color=col, va="center")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length")
        ax.set_title(f"{dtype.upper()}, d = 64, causal, forward+backward", fontsize=9)
        _style(ax)
    axes[0].set_ylabel("latency (ms)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "flash_latency.png"), dpi=200)
    plt.close(fig)


def attention_figure(res: str, out: str):
    rows = read_jsonl(os.path.join(res, "attention.jsonl"))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for impl, col, mk in [("eager", BLACK, "o"), ("compiled", BLUE, "s")]:
        for ax, key, title in [(axes[0], "fwd_ms", "forward"), (axes[1], "bwd_ms", "backward")]:
            pts = [(r["seq_len"], r[key]) for r in rows if r["impl"] == impl and r["d_model"] == 64 and ok(r)]
            if pts:
                pts.sort()
                ax.plot(*zip(*pts), marker=mk, color=col, lw=1.5, ms=4)
                ax.annotate(impl, pts[-1], textcoords="offset points", xytext=(4, 0), fontsize=7, color=col, va="center")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("sequence length")
            ax.set_title(f"{title}, batch 8, d = 64", fontsize=9)
            _style(ax)
    axes[0].set_ylabel("latency (ms)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "attention_latency.png"), dpi=200)
    plt.close(fig)


def mixed_figure(res: str, out: str):
    rows = read_jsonl(os.path.join(res, "mixed.jsonl"))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for size, col, mk in [("small", BLUE, "o"), ("medium", RED, "s")]:
        pts = []
        for ctx in [128, 256, 512, 1024]:
            a = find(rows, size=size, context_length=ctx, mode="forward_backward", mixed=None)
            b = find(rows, size=size, context_length=ctx, mode="forward_backward", mixed="bf16")
            if a and b and ok(a) and ok(b):
                pts.append((ctx, (a["fwd_ms"] + a["bwd_ms"]) / (b["fwd_ms"] + b["bwd_ms"])))
        if pts:
            ax.plot(*zip(*pts), marker=mk, color=col, lw=1.5, ms=4)
            ax.annotate(size, pts[-1], textcoords="offset points", xytext=(4, 0), fontsize=8, color=col, va="center")
    ax.axhline(1.0, color=BLACK, lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length")
    ax.set_ylabel("BF16 speed-up (fwd+bwd)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mixed_speedup.png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/figures")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for fn in (flash_figure, attention_figure, mixed_figure):
        try:
            fn(args.results, args.out)
        except Exception as err:
            print(f"[plot_results] {fn.__name__} failed: {err}")


if __name__ == "__main__":
    main()
