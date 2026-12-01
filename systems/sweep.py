"""Run the end-to-end benchmark sweeps, one subprocess per configuration (so an OOM in one
configuration cannot poison the CUDA state of the next one).

    uv run python -m systems.sweep e2e        # §1.1.3 (b)
    uv run python -m systems.sweep warmup     # §1.1.3 (c)
    uv run python -m systems.sweep mixed      # §1.1.5 (c)
    uv run python -m systems.sweep compile    # §1.3 torch_compile (b)
    uv run python -m systems.sweep memory     # §1.1.6
Results are appended to results/<sweep>.jsonl (the file is reset at the start of the sweep).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys

SIZES = ["small", "medium"]
CONTEXTS = [128, 256, 512, 1024]


def _configs(name: str):
    if name == "e2e":
        for size, ctx, mode in itertools.product(SIZES, CONTEXTS, ["forward", "forward_backward", "train_step"]):
            yield dict(size=size, context_length=ctx, mode=mode)
    elif name == "warmup":
        for size, w in itertools.product(SIZES, [0, 1, 2, 5]):
            yield dict(size=size, context_length=512, mode="forward_backward", warmup=w)
    elif name == "mixed":
        for size, ctx, mode, mixed in itertools.product(
            SIZES, CONTEXTS, ["forward", "forward_backward"], ["none", "bf16"]
        ):
            yield dict(size=size, context_length=ctx, mode=mode, mixed=mixed)
    elif name == "compile":
        for size, ctx, mode, comp in itertools.product(SIZES, CONTEXTS, ["forward", "train_step"], [False, True]):
            yield dict(size=size, context_length=ctx, mode=mode, compile=comp)
    elif name == "memory":
        for ctx, mode, mixed in itertools.product([128, 256, 512], ["forward", "train_step"], ["none", "bf16"]):
            snap = f"results/memory/snapshot_small_{ctx}_{mode}_{mixed}.pickle"
            yield dict(size="small", context_length=ctx, mode=mode, mixed=mixed, warmup=3, steps=1, memory_snapshot=snap)
    else:
        raise ValueError(name)


def _to_argv(cfg: dict) -> list[str]:
    argv = []
    for k, v in cfg.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                argv.append(flag)
        else:
            argv += [flag, str(v)]
    return argv


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("sweep", choices=["e2e", "warmup", "mixed", "compile", "memory"])
    p.add_argument("--out-dir", default="results")
    p.add_argument("--size", action="append", help="restrict to these model sizes (repeatable)")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args for systems.benchmark")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "memory"), exist_ok=True)
    out = os.path.join(args.out_dir, f"{args.sweep}.jsonl")
    if os.path.exists(out):
        os.remove(out)

    for cfg in _configs(args.sweep):
        if args.size and cfg["size"] not in args.size:
            continue
        cmd = [sys.executable, "-m", "systems.benchmark", *_to_argv(cfg), "--output", out, "--tag", args.sweep]
        cmd += args.extra
        print(">>>", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            # A crash that is not a caught OOM (for example a CUDA error raised outside the try block).
            rec = dict(cfg, status=f"error(rc={proc.returncode})", tag=args.sweep)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
