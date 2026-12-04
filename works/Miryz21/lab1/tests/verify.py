#!/usr/bin/env python3
"""Сверка результата Lab 1 с эталоном NumPy.

Читает вход («N alpha», затем N пар «x y») и выход программы — N строк
«x+y alpha*x+y max(0,x)» (только числа). Сравнивает с a+b, alpha*a+b,
maximum(a, 0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

COLUMNS = ("add", "saxpy", "relu")


def main() -> int:
    parser = argparse.ArgumentParser(description="Сверка с эталоном NumPy")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()

    values = args.input.read_text(encoding="utf-8").split()
    n = int(float(values[0]))
    alpha = float(values[1])
    rest = np.asarray([float(v) for v in values[2 : 2 + 2 * n]], dtype=np.float64)
    # Эталон считает по тем же float32-значениям, которые получает GPU:
    # исходные десятичные числа округляются до float32 при чтении программой.
    a = rest[0::2].astype(np.float32).astype(np.float64)
    b = rest[1::2].astype(np.float32).astype(np.float64)

    expected = {
        "add": a + b,
        "saxpy": alpha * a + b,
        "relu": np.maximum(a, 0.0),
    }
    # Допуск по масштабу слагаемых (а не по |результата|): при вычитании
    # близких величин округление float32 даёт погрешность порядка ulp слагаемых.
    scales = {
        "add": np.abs(a) + np.abs(b),
        "saxpy": np.abs(alpha * a) + np.abs(b),
        "relu": np.abs(a),
    }

    rows = [
        line.split()
        for line in args.output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != n:
        print(f"Выход: {len(rows)} строк, ожидалось {n}")
        return 1
    if any(len(r) != 3 for r in rows):
        print("Выход: в строке должно быть ровно 3 числа (x+y alpha*x+y max(0,x))")
        return 1
    got = np.asarray(rows, dtype=np.float64)  # форма (n, 3): столбцы add, saxpy, relu

    worst = 0.0
    failed = False
    for k, name in enumerate(COLUMNS):
        ref = expected[name]
        diff = np.abs(got[:, k] - ref)
        limit = args.atol + args.rtol * scales[name]
        bad = int(np.count_nonzero(diff > limit))
        worst = max(worst, float(diff.max(initial=0.0)))
        status = "OK" if bad == 0 else f"РАСХОЖДЕНИЕ ({bad} элементов)"
        print(f"{name}: max|diff|={float(diff.max(initial=0.0)):.3e} — {status}")
        if bad:
            failed = True

    print(f"Итог: max|diff|={worst:.3e}, допуск atol={args.atol} rtol={args.rtol}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
