#!/usr/bin/env python3
"""Генератор входов Lab 2: «M K N», затем A (M×K) и B (K×N) по строкам, FP32."""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kind", choices=["uniform", "exact"], default="uniform")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    shape_a = (args.m, args.k)
    shape_b = (args.k, args.n)
    if args.kind == "exact":
        # Целые от -3 до 3: произведения и суммы точны в FP32, ожидаем точное совпадение.
        a = rng.integers(-3, 4, shape_a).astype(np.float32)
        b = rng.integers(-3, 4, shape_b).astype(np.float32)
    else:
        a = rng.uniform(-10.0, 10.0, shape_a).astype(np.float32)
        b = rng.uniform(-10.0, 10.0, shape_b).astype(np.float32)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"{args.m} {args.k} {args.n}\n")
        for mat in (a, b):
            for row in mat:
                f.write(" ".join(f"{v:.9g}" for v in row) + "\n")


if __name__ == "__main__":
    main()
