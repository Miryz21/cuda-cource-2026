#!/usr/bin/env python3
"""Сверка выхода Lab 2 с FP64-эталоном numpy по допуску gamma(2K)*S_ij (u=2^-24)."""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        m, k, n = (int(x) for x in f.readline().split())
        a = np.array([[float(v) for v in f.readline().split()] for _ in range(m)], dtype=np.float32)
        b = np.array([[float(v) for v in f.readline().split()] for _ in range(k)], dtype=np.float32)

    with open(args.output, encoding="utf-8") as f:
        mo, no = (int(x) for x in f.readline().split())
        assert (mo, no) == (m, n), f"заголовок {mo} {no} != {m} {n}"
        c = np.empty((m, n), dtype=np.float32)
        for i in range(m):
            c[i] = [float(v) for v in f.readline().split()]

    ref = a.astype(np.float64) @ b.astype(np.float64)
    s = np.abs(a.astype(np.float64)[:, :, None]) * np.abs(
        b.astype(np.float64)[None, :, :]
    )  # [m,k,n] = |A_ik|*|B_kj|
    s = s.sum(axis=1)  # S_ij
    u = 2.0**-24
    q = 2.0 * k
    gamma = (q * u) / (1.0 - q * u)
    diff = np.abs(c.astype(np.float64) - ref)
    ratio = np.where(s > 0, diff / (gamma * s), np.where(diff == 0, 0.0, np.inf))
    ok = bool(np.all(diff <= gamma * s + 1e-300) and np.all(np.isfinite(c)))
    print(
        f"verify: M={m} K={k} N={n} max|diff|={diff.max():.3e} "
        f"max ratio gamma(2K)*S={ratio.max():.3e} — {'OK' if ok else 'РАСХОЖДЕНИЕ'}"
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
