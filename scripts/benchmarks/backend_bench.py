#!/usr/bin/env python3
"""Benchmark TorchLean native backends against raw PyTorch.

Expected flow:

  # Build/run TorchLean first, for example:
  # lake -K cuda=true -K libtorch=true ... exe torchlean_backend_bench -- --iters 20
  python3 scripts/benchmarks/backend_bench.py \
    --torchlean-csv build/backend_bench/torchlean_backends.csv \
    --out-dir build/backend_bench

The script adds the PyTorch baseline for the same synthetic forward workloads and writes:
- backend_latency_grouped.png
- backend_speedup_vs_pytorch.png
- backend_latency_by_backend.png
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path


BACKEND_ORDER = ["TorchLean+ATen", "TorchLean+custom CUDA", "PyTorch"]


def dims_for(preset: str):
    if preset == "xlarge":
        return {
            "mlp": (256, 2048, 4096, 2048),
            "cnn": (3, 512, 224, 224, 3),
            "vit": (512, 1024),
            "gpt2": (512, 1024, 4096),
            "mlp_hidden_layers": 4,
            "cnn_layers": 12,
            "transformer_layers": 4,
        }
    if preset == "large":
        return {
            "mlp": (256, 2048, 4096, 2048),
            "cnn": (3, 128, 512, 512, 3),
            "vit": (512, 1024),
            "gpt2": (512, 1024, 4096),
            "mlp_hidden_layers": 1,
            "cnn_layers": 1,
            "transformer_layers": 1,
        }
    return {
        "mlp": (64, 512, 1024, 256),
        "cnn": (3, 32, 64, 64, 3),
        "vit": (64, 256),
        "gpt2": (128, 768, 3072),
        "mlp_hidden_layers": 1,
        "cnn_layers": 1,
        "transformer_layers": 1,
    }


def workload_name(base: str, preset: str) -> str:
    return f"{base} actual" if preset == "xlarge" else base


def mlp_weight_scale(fan_in: int, layer: int) -> float:
    return 0.25 / math.sqrt(float(fan_in)) / float(layer + 1)


def transformer_weight_scale(d_model: int, layer: int) -> float:
    return 0.08 / math.sqrt(float(d_model)) / float(layer + 1)


def gpt_weight_scale(d_model: int, layer: int) -> float:
    return 0.04 / math.sqrt(float(d_model)) / float(layer + 1)


def deterministic_tensor(torch, shape, scale=0.01, device="cuda"):
    n = math.prod(shape)
    idx = torch.arange(n, dtype=torch.float32, device=device)
    vals = ((idx * 1103515245 + 12345).remainder(997) - 498.0) * scale
    return vals.reshape(shape).contiguous()


def bench(fn, iters: int, torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        out = fn()
        # Match the TorchLean benchmark: force the GPU work and read a scalar.
        _ = out.sum().item()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1000.0 / iters


def pytorch_rows(iters: int, preset: str):
    import torch
    import torch.nn.functional as F

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    dims = dims_for(preset)

    rows = []

    batch, in_dim, hidden, out_dim = dims["mlp"]
    mlp_hidden_layers = dims["mlp_hidden_layers"]
    x = deterministic_tensor(torch, (batch, in_dim), device=device)
    w1 = deterministic_tensor(torch, (in_dim, hidden), mlp_weight_scale(in_dim, 0), device=device)
    mid_ws = [
        deterministic_tensor(torch, (hidden, hidden), mlp_weight_scale(hidden, layer), device=device)
        for layer in range(1, mlp_hidden_layers)
    ]
    w2 = deterministic_tensor(torch, (hidden, out_dim), mlp_weight_scale(hidden, mlp_hidden_layers + 1), device=device)
    def mlp_forward():
        h = F.relu(x @ w1)
        for w_mid in mid_ws:
            h = F.relu(h @ w_mid)
        return h @ w2
    rows.append({
        "workload": workload_name("MLP", preset),
        "backend": "PyTorch",
        "mean_ms": bench(mlp_forward, iters, torch),
        "iters": iters,
        "device": device,
    })

    in_c, out_c, height, width, kernel = dims["cnn"]
    cnn_layers = dims["cnn_layers"]
    padding = 1
    x = deterministic_tensor(torch, (1, in_c, height, width), device=device)
    weight = deterministic_tensor(torch, (out_c, in_c, kernel, kernel), device=device)
    bias = deterministic_tensor(torch, (out_c,), device=device)
    mid_convs = [
        (
            deterministic_tensor(torch, (out_c, out_c, kernel, kernel), transformer_weight_scale(out_c, layer), device=device),
            deterministic_tensor(torch, (out_c,), transformer_weight_scale(out_c, layer), device=device),
        )
        for layer in range(1, cnn_layers)
    ]
    def cnn_forward():
        h = F.relu(F.conv2d(x, weight, bias, stride=1, padding=padding))
        for w_mid, b_mid in mid_convs:
            h = F.relu(F.conv2d(h, w_mid, b_mid, stride=1, padding=padding))
        return h
    rows.append({
        "workload": workload_name("CNN", preset),
        "backend": "PyTorch",
        "mean_ms": bench(cnn_forward, iters, torch),
        "iters": iters,
        "device": device,
    })

    def attention(x, wq, wk, wv, wo):
        q = x @ wq
        k = x @ wk
        v = x @ wv
        probs = torch.softmax((q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1])), dim=-1)
        return (probs @ v) @ wo

    tokens, d_model = dims["vit"]
    transformer_layers = dims["transformer_layers"]
    ffn_hidden = 4 * d_model
    x = deterministic_tensor(torch, (tokens, d_model), device=device)
    vit_layers = []
    for layer in range(transformer_layers):
        scale = transformer_weight_scale(d_model, layer)
        vit_layers.append((
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, ffn_hidden), scale, device=device),
            deterministic_tensor(torch, (ffn_hidden, d_model), scale, device=device),
        ))
    def vit_forward():
        h = x
        for wq, wk, wv, wo, w1, w2 in vit_layers:
            h = F.relu(attention(h, wq, wk, wv, wo) @ w1) @ w2
        return h
    rows.append({
        "workload": workload_name("ViT", preset),
        "backend": "PyTorch",
        "mean_ms": bench(vit_forward, iters, torch),
        "iters": iters,
        "device": device,
    })

    tokens, d_model, hidden = dims["gpt2"]
    x = deterministic_tensor(torch, (tokens, d_model), gpt_weight_scale(d_model, 0), device=device)
    gpt_layers = []
    for layer in range(transformer_layers):
        scale = gpt_weight_scale(d_model, layer)
        gpt_layers.append((
            deterministic_tensor(torch, (d_model,), 0.001, device=device),
            deterministic_tensor(torch, (d_model,), 0.001, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, d_model), scale, device=device),
            deterministic_tensor(torch, (d_model, hidden), scale, device=device),
            deterministic_tensor(torch, (hidden, d_model), scale, device=device),
        ))
    def gpt_forward():
        h = x
        for gamma, beta, wq, wk, wv, wo, w1, w2 in gpt_layers:
            z = F.layer_norm(h, (d_model,), gamma, beta, eps=1e-5)
            h = F.relu(attention(z, wq, wk, wv, wo) @ w1) @ w2
        return h
    rows.append({
        "workload": workload_name("GPT2", preset),
        "backend": "PyTorch",
        "mean_ms": bench(gpt_forward, iters, torch),
        "iters": iters,
        "device": device,
    })

    return rows


def read_torchlean_csv(path: Path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["mean_ms"] = float(row["mean_ms"])
        row["iters"] = int(row["iters"])
    return rows


def write_combined_csv(path: Path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["workload", "backend", "mean_ms", "iters", "device"])
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, out_dir: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)

    workload_order = []
    for row in rows:
        if row["workload"] not in workload_order:
            workload_order.append(row["workload"])

    table = {(r["workload"], r["backend"]): float(r["mean_ms"]) for r in rows}
    x = np.arange(len(workload_order))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, backend in enumerate(BACKEND_ORDER):
        vals = [table.get((w, backend), float("nan")) for w in workload_order]
        ax.bar(x + (i - 1) * width, vals, width, label=backend)
    ax.set_xticks(x)
    ax.set_xticklabels(workload_order, rotation=10, ha="right")
    ax.set_ylabel("mean latency per forward (ms)")
    ax.set_title("TorchLean native backend latency vs PyTorch")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "backend_latency_grouped.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for backend in ["TorchLean+ATen", "TorchLean+custom CUDA"]:
        vals = []
        for workload in workload_order:
            py = table.get((workload, "PyTorch"), float("nan"))
            other = table.get((workload, backend), float("nan"))
            vals.append(py / other if other and not math.isnan(other) else float("nan"))
        ax.plot(workload_order, vals, marker="o", linewidth=2, label=backend)
    ax.axhline(1.0, color="black", linewidth=1, alpha=0.5)
    ax.set_ylabel("speedup vs PyTorch (>1 is faster)")
    ax.set_title("Speedup relative to raw PyTorch")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "backend_speedup_vs_pytorch.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, backend in zip(axes, BACKEND_ORDER):
        vals = [table.get((w, backend), float("nan")) for w in workload_order]
        ax.bar(workload_order, vals, color="#365f91")
        ax.set_title(backend)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("mean latency per forward (ms)")
    fig.suptitle("Latency by backend")
    fig.tight_layout()
    fig.savefig(out_dir / "backend_latency_by_backend.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torchlean-csv", type=Path, default=Path("build/backend_bench/torchlean_backends.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("build/backend_bench"))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--preset", choices=["small", "large", "xlarge"], default="small")
    args = parser.parse_args()

    rows = read_torchlean_csv(args.torchlean_csv) + pytorch_rows(args.iters, args.preset)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_combined_csv(args.out_dir / "backend_bench_combined.csv", rows)
    plot(rows, args.out_dir)
    for row in rows:
        print(f"{row['workload']:10s} | {row['backend']:22s} | {float(row['mean_ms']):9.4f} ms | {row['device']}")


if __name__ == "__main__":
    main()
