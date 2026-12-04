#!/usr/bin/env python3
"""Генерация входных изображений Lab 3 (8-битные PNG, без альфа).

Создаёт: постоянное, градиентное, пример из задания 3x3, малые размеры
(1x1, 2x2, 3x3, 5x1), размер, не кратный блоку, и RGB-картинку с резкой
вертикальной границей (проверка grayscale-формулы).
"""

from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "data"


def save_gray(arr: np.ndarray, name: str) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="L").save(OUT / name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    save_gray(np.full((64, 64), 128, dtype=np.uint8), "constant.png")

    w, h = 100, 80
    grad = np.tile((np.arange(w) * 7) % 256, (h, 1)).astype(np.uint8)
    save_gray(grad, "gradient.png")

    spec = np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], dtype=np.uint8)
    save_gray(spec, "spec3x3.png")

    save_gray(np.full((1, 1), 200, dtype=np.uint8), "tiny1x1.png")
    save_gray(np.full((2, 2), 7, dtype=np.uint8), "tiny2x2.png")
    save_gray(np.full((5, 1), 250, dtype=np.uint8), "h1x5.png")
    save_gray(np.full((1, 7), 3, dtype=np.uint8), "v7x1.png")

    w, h = 47, 31  # не кратно ни 32x8, ни тайлам shared
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    pattern = (xs // 4 + ys // 6) % 2 * 200
    save_gray(pattern.astype(np.uint8), "odd47x31.png")

    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[..., 2] = 255  # синий фон
    rgb[:, 32:, 0] = 255  # правая половина — красный
    Image.fromarray(rgb, mode="RGB").save(OUT / "rgb_edge.png")

    print(f"Сгенерировано изображений в {OUT}")


if __name__ == "__main__":
    main()
