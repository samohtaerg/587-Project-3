"""§1.1.6: turn memory snapshots into figures, the official memory_viz HTML, and allocation reports.

    uv run python -m systems.memory_analysis results/memory/*.pickle --out-dir results/memory

For each snapshot <name>.pickle this writes
    <name>_timeline.png   active memory over time (reconstructed from the allocator trace)
    <name>.html           the same "Active Memory Timeline" view as pytorch.org/memory_viz
                          (open it in a browser; dropping the pickle on pytorch.org/memory_viz also works)
    <name>_largest.txt    the largest allocations with the Python frames that created them
and one summary file largest_allocations.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MB = 1024**2


def _trace(snapshot: dict) -> list[dict]:
    traces = snapshot.get("device_traces", [])
    # pick the device with the most events
    return max(traces, key=len) if traces else []


def _active_at_end(snapshot: dict) -> int:
    total = 0
    for seg in snapshot.get("segments", []):
        for b in seg.get("blocks", []):
            if b.get("state") == "active_allocated":
                total += b.get("size", 0)
    return total


def timeline(snapshot: dict) -> tuple[list[float], list[float]]:
    events = _trace(snapshot)
    use_requested = any(e.get("action") == "free_requested" for e in events)
    free_action = "free_requested" if use_requested else "free_completed"
    deltas, net = [], 0
    for e in events:
        a = e.get("action")
        if a == "alloc":
            d = e["size"]
        elif a == free_action:
            d = -e["size"]
        else:
            continue
        net += d
        deltas.append((e.get("time_us", len(deltas)), d))
    baseline = _active_at_end(snapshot) - net  # memory that was live before recording started
    t0 = deltas[0][0] if deltas else 0
    xs, ys, cur = [], [], baseline
    for t, d in deltas:
        cur += d
        xs.append((t - t0) / 1e3)  # ms
        ys.append(cur / MB)
    return xs, ys


def _py_frames(frames: list[dict], k: int = 6) -> list[str]:
    out = []
    for f in frames:
        fn = f.get("filename", "")
        if fn.endswith(".py") and "/torch/" not in fn:
            out.append(f"{os.path.basename(fn)}:{f.get('line')}:{f.get('name')}")
        if len(out) >= k:
            break
    if not out:  # fall back to anything python-level
        out = [f"{os.path.basename(f.get('filename',''))}:{f.get('line')}:{f.get('name')}" for f in frames[:k]]
    return out


def largest_allocations(snapshot: dict, top: int = 10) -> list[dict]:
    allocs = [e for e in _trace(snapshot) if e.get("action") == "alloc"]
    sizes = Counter(e["size"] for e in allocs)
    allocs.sort(key=lambda e: -e["size"])
    seen, res = set(), []
    for e in allocs:
        key = (e["size"], tuple(_py_frames(e.get("frames", []), 3)))
        if key in seen:
            continue
        seen.add(key)
        res.append(dict(size_mb=e["size"] / MB, count_of_this_size=sizes[e["size"]], frames=_py_frames(e.get("frames", []))))
        if len(res) >= top:
            break
    return res


def analyze(path: str, out_dir: str) -> dict:
    with open(path, "rb") as f:
        snap = pickle.load(f)
    name = os.path.splitext(os.path.basename(path))[0]

    xs, ys = timeline(snap)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(xs, [y / 1024 for y in ys], color="#1f3a93", lw=1.2)
    ax.fill_between(xs, [y / 1024 for y in ys], color="#1f3a93", alpha=0.15)
    ax.set_xlabel("time since recording started (ms)")
    ax.set_ylabel("active memory (GiB)")
    ax.set_title(name.replace("snapshot_", "").replace("_", " "))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    png = os.path.join(out_dir, f"{name}_timeline.png")
    fig.savefig(png, dpi=200)
    plt.close(fig)

    try:
        from torch.cuda._memory_viz import trace_plot

        with open(os.path.join(out_dir, f"{name}.html"), "w") as f:
            f.write(trace_plot(snap))
    except Exception as err:  # pragma: no cover
        print(f"could not write memory_viz html for {name}: {err}")

    big = largest_allocations(snap)
    with open(os.path.join(out_dir, f"{name}_largest.txt"), "w") as f:
        for b in big:
            f.write(f"{b['size_mb']:.2f} MiB  (x{b['count_of_this_size']})\n")
            for fr in b["frames"]:
                f.write(f"      {fr}\n")
    return dict(name=name, timeline_png=png, peak_from_trace_mb=max(ys) if ys else None, largest=big)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("snapshots", nargs="+")
    p.add_argument("--out-dir", default="results/memory")
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    for path in args.snapshots:
        try:
            summary.append(analyze(path, args.out_dir))
            print("analyzed", path)
        except Exception as err:
            print(f"failed on {path}: {err}")
    with open(os.path.join(args.out_dir, "largest_allocations.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
