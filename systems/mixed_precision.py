"""§1.1.5: mixed_precision_accumulation and benchmarking_mixed_precision (a).

    uv run python -m systems.mixed_precision --out results/mixed_precision.json
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn as nn


def accumulation_experiment() -> dict:
    out = {}

    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float32)
    out["fp32_acc_fp32_add"] = s.item()

    s = torch.tensor(0, dtype=torch.float16)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    out["fp16_acc_fp16_add"] = s.item()

    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    out["fp32_acc_fp16_add"] = s.item()

    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        x = torch.tensor(0.01, dtype=torch.float16)
        s += x.type(torch.float32)
    out["fp32_acc_fp16_upcast"] = s.item()

    out["fp16_value_of_0.01"] = torch.tensor(0.01, dtype=torch.float16).item()
    return out


class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x


def toy_dtypes(device: str, dtype: torch.dtype) -> dict:
    model = ToyModel(20, 5).to(device)
    x = torch.randn(8, 20, device=device)
    y = torch.randint(0, 5, (8,), device=device)
    seen = {}

    def hook(name):
        def fn(_module, _inp, out):
            seen[name] = str(out.dtype)

        return fn

    model.fc1.register_forward_hook(hook("fc1 output"))
    model.ln.register_forward_hook(hook("layernorm output"))

    with torch.autocast(device_type=torch.device(device).type, dtype=dtype):
        seen["parameters (inside autocast)"] = sorted({str(p.dtype) for p in model.parameters()})
        logits = model(x)
        seen["logits"] = str(logits.dtype)
        loss = nn.functional.cross_entropy(logits, y)
        seen["loss"] = str(loss.dtype)
    loss.backward()
    seen["gradients"] = sorted({str(p.grad.dtype) for p in model.parameters()})
    return seen


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/mixed_precision.json")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"device": device, "accumulation": accumulation_experiment()}
    res["toy_fp16"] = toy_dtypes(device, torch.float16)
    res["toy_bf16"] = toy_dtypes(device, torch.bfloat16)
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
