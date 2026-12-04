#!/usr/bin/env python3
"""Численная проверка карты границ Lab 3 против библиотечного эталона SciPy.

Эталон собирается, как предложено в задании, из библиотечных операций:
grayscale Y = (299R + 587G + 114B + 500) // 1000, две свёртки масками Собеля
(scipy.ndimage.correlate, mode='nearest' — то же clamp-to-edge, что делает
ядро), модуль градиента round(sqrt(Gx^2 + Gy^2)), clamp 255. Границы
согласованы с фильтром: внешняя рамка выхода — точный ноль, изображение
шириной или высотой < 3 — полностью нулевое. Если SciPy недоступен, эталон
собирается теми же масками на numpy (совпадение проверялось).
Сравнение: на рамке — точное совпадение; внутри — допуск TOL.
Код возврата: 0 — успех.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

TOL = 5

GX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.int64)
GY = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.int64)


def load_gray(path: Path) -> np.ndarray:
    img = Image.open(path)
    if img.mode == "RGB":
        r, g, b = (np.asarray(img, dtype=np.int64)[:, :, i] for i in range(3))
        return (299 * r + 587 * g + 114 * b + 500) // 1000
    arr = np.asarray(img.convert("L"), dtype=np.int64)
    return arr


def sobel_ref(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.int64)
    if w < 3 or h < 3:
        return out
    try:
        from scipy import ndimage

        # correlate отдаёт полную карту; внутренний слой совпадает с окном 3×3.
        gx = ndimage.correlate(gray, GX, mode="nearest")[1:-1, 1:-1]
        gy = ndimage.correlate(gray, GY, mode="nearest")[1:-1, 1:-1]
    except ImportError:
        p = gray
        gx = (p[0:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (
            p[0:-2, 0:-2] + 2 * p[1:-1, 0:-2] + p[2:, 0:-2]
        )
        gy = (p[2:, 0:-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (
            p[0:-2, 0:-2] + 2 * p[0:-2, 1:-1] + p[0:-2, 2:]
        )
    mag = np.sqrt(gx.astype(np.float64) ** 2 + gy.astype(np.float64) ** 2)
    out[1:-1, 1:-1] = np.minimum(np.floor(mag + 0.5), 255)
    return out


def main() -> int:
    if len(sys.argv) != 3:
        print("использование: verify.py <вход.png> <результат.png>")
        return 2
    inp, outp = Path(sys.argv[1]), Path(sys.argv[2])
    gray = load_gray(inp)
    ref = sobel_ref(gray)
    got = np.asarray(Image.open(outp).convert("L"), dtype=np.int64)
    if got.shape != ref.shape:
        print(f"размер не совпал: {got.shape} != {ref.shape}")
        return 1

    frame = np.zeros(ref.shape, dtype=bool)
    frame[0, :] = frame[-1, :] = True
    frame[:, 0] = frame[:, -1] = True
    frame_err = int(np.abs(got - ref)[frame].max()) if frame.any() else 0
    inner = ~frame
    diff = np.abs(got - ref)[inner]
    max_err = int(diff.max()) if diff.size else 0
    mismatch = int((diff > TOL).sum())

    print(f"frame_max_err={frame_err} max_err={max_err} mismatches={mismatch} tol={TOL}")
    if frame_err != 0:
        print("FAIL: на рамке ожидается точный ноль")
        return 1
    if mismatch > 0:
        print("FAIL: есть пиксели вне допуска")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
