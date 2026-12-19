#!/usr/bin/env python3
"""Проверка качества обучения lab4: test MSE против порога.

Вход (argv): пути к train.txt (пары 'x y'), test.txt (только x) и файл
предсказаний из eval-режима (по одному конечному числу на строку,
в порядке входа).

Что считается:
  - константа c = mean(y_train) и её ошибка на точках теста
    const_mse = mean((c - sin(x))**2);
  - MSE сети = mean((pred - sin(x))**2) по точкам теста;
  - вердикт: MSE <= 0.2 * const_mse (лаб4.md: не более 20% ошибки
    константного прогноза; на равномерной сетке по всему интервалу
    это около 0.10).

Коды выхода: 0 — PASS; 1 — MSE выше порога; 2 — ошибка входа
(нет файла, неразбираемая строка, не конечное число, несовпадение
количества).
"""

import math
import sys


def fail(msg: str) -> None:
    """Сообщение в stderr и выход с кодом 2 (ошибка входа)."""
    print(msg, file=sys.stderr)
    sys.exit(2)


def read_lines(path: str) -> list[str]:
    """Непустые строки файла; открыть/прочитать не удалось — код 2."""
    try:
        with open(path, encoding="utf-8") as f:
            return [line for line in f if line.strip()]
    except (OSError, UnicodeDecodeError):
        fail(f"Не удаётся открыть файл: {path}")


def read_train_ys(path: str) -> list[float]:
    """Столбец y из train.txt: пары 'x y', по одной на строку."""
    ys: list[float] = []
    for i, line in enumerate(read_lines(path), 1):
        try:
            parts = [float(token) for token in line.split()]
        except ValueError:
            fail(f"{path}:{i}: строка не разбирается: '{line.strip()}'")
        if len(parts) != 2:
            fail(f"{path}:{i}: ожидалась пара 'x y': '{line.strip()}'")
        ys.append(parts[1])
    return ys


def read_values(path: str) -> list[float]:
    """Конечные числа, по одному на строку (x теста и предсказания)."""
    values: list[float] = []
    for i, line in enumerate(read_lines(path), 1):
        try:
            value = float(line)
        except ValueError:
            fail(f"{path}:{i}: строка не разбирается: '{line.strip()}'")
        if not math.isfinite(value):
            fail(f"{path}:{i}: не конечное число: '{line.strip()}'")
        values.append(value)
    return values


def main() -> None:
    if len(sys.argv) != 4:
        print("Использование: check_mse.py <train.txt> <test.txt> <pred.txt>", file=sys.stderr)
        sys.exit(2)
    train_path, test_path, pred_path = sys.argv[1:4]

    ys_train = read_train_ys(train_path)
    xs = read_values(test_path)
    preds = read_values(pred_path)
    if not ys_train:
        fail(f"{train_path}: нет точек")
    if not xs:
        fail(f"{test_path}: нет точек")
    if len(preds) != len(xs):
        fail(f"предсказаний {len(preds)} != точек теста {len(xs)}")

    # Порог из lab4.md: 20% ошибки константного прогноза (c = mean(y_train)).
    const = sum(ys_train) / len(ys_train)
    mse = sum((p - math.sin(x)) ** 2 for p, x in zip(preds, xs)) / len(xs)
    const_mse = sum((const - math.sin(x)) ** 2 for x in xs) / len(xs)
    threshold = 0.2 * const_mse

    # Отчётные числа (лаб4.md, строка 32) и несколько конкретных предсказаний.
    print(f"train={len(ys_train)} test={len(xs)} pred={len(preds)}")
    print(f"const=mean(y_train)={const:.6f}")
    print(f"MSE={mse:.6f} const_mse={const_mse:.6f} порог={threshold:.6f}")
    for k in range(min(3, len(xs))):
        print(f"  x={xs[k]:.6f} pred={preds[k]:.6f} sin(x)={math.sin(xs[k]):.6f}")
    if mse <= threshold:
        print(f"PASS: MSE={mse:.6f} <= порога={threshold:.6f}")
    else:
        print(f"FAIL: MSE={mse:.6f} > порога={threshold:.6f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
