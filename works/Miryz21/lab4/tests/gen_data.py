#!/usr/bin/env python3
"""Генерация датасета Lab 4: sin(x) на [-pi, pi].

Датасет детерминированный: равномерная сетка из N_POINTS точек, включая
концы интервала; случайности и сида нет. Сплит по остатку от деления на 8:
test — i % 8 == 0 (250), val — i % 8 == 4 (250), остальное train (1500).
Пересечения частям исключены построением.

Создаёт в data/:
  train.txt — пары 'x y' по одной на строку (вход --mode train);
  val.txt   — только x (вход eval; подбор гиперпараметров);
  test.txt  — только x (вход eval; итоговая проверка).

Фloat'ы пишутся в краткой round-trip-форме (str), поэтому C++ strtod
воспроизводит те же double. Метки y для val/test в файлы не дублируются:
сравнение предсказаний делает tests/check_mse.py, пересчитывая sin(x) по x
из того же файла (предсказания идут в порядке входа).
"""

import math
from pathlib import Path

N_POINTS = 2000
OUT = Path(__file__).resolve().parent.parent / "data"


def grid_x(n: int) -> list[float]:
    """Равномерная сетка из n точек на [-pi, pi], включая концы."""
    step = 2.0 * math.pi / (n - 1)
    return [-math.pi + i * step for i in range(n)]


def write_pairs(path: Path, xs: list[float]) -> None:
    """Пишет пары 'x y' (y = sin(x)), по одной на строку."""
    with path.open("w", encoding="utf-8") as f:
        for x in xs:
            f.write(f"{x} {math.sin(x)}\n")


def write_xs(path: Path, xs: list[float]) -> None:
    """Пишет x без меток, по одному на строку (формат входа eval)."""
    with path.open("w", encoding="utf-8") as f:
        for x in xs:
            f.write(f"{x}\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    xs = grid_x(N_POINTS)
    test = [x for i, x in enumerate(xs) if i % 8 == 0]
    val = [x for i, x in enumerate(xs) if i % 8 == 4]
    train = [x for i, x in enumerate(xs) if i % 8 not in (0, 4)]

    write_pairs(OUT / "train.txt", train)
    write_xs(OUT / "val.txt", val)
    write_xs(OUT / "test.txt", test)
    print(f"train={len(train)} val={len(val)} test={len(test)} -> {OUT}")


if __name__ == "__main__":
    main()
