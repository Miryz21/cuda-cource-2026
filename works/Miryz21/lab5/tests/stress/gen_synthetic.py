#!/usr/bin/env python3
"""Генератор синтетического датасета в формате CIFAR-100 из lab5.md.

Каждый класс 0..99 — свой learnable-узор: низкочастотная случайная функция
+ шум; модель должна различать узоры, это легко бьёт константный прогноз.
Формат записи: coarse-метка, fine-метка, R, G, B.

Запуск: python gen_synthetic.py <выход.bin> <число записей> [зерно]
"""

import sys

import numpy as np

RECORD_SIZE = 3074
IMAGE_SIZE = 32


def smooth_pattern(rng: np.random.Generator) -> np.ndarray:
    """Низкочастотный узор: интерполяция случайной сетки 4x4 до 32x32."""
    coarse = rng.random((4, 4))
    # Двукратная билинейная интерполяция: 4x4 -> 8x8 -> ... -> 32x32.
    pattern = coarse
    while pattern.shape[0] < IMAGE_SIZE:
        pattern = np.repeat(np.repeat(pattern, 2, axis=0), 2, axis=1)
        pattern = (pattern[:-1, :-1] + pattern[1:, :-1] + pattern[:-1, 1:] + pattern[1:, 1:]) / 4.0
        # Возвращаем размер: после усреднения меньше на 1 по осям.
        pattern = np.pad(pattern, ((0, 1), (0, 1)), mode="edge")
    return pattern


def make_record(rng: np.random.Generator, fine: int) -> bytes:
    pattern = smooth_pattern(rng)
    noise = rng.normal(0.0, 0.15, (IMAGE_SIZE, IMAGE_SIZE))
    gray = np.clip(pattern + noise, 0.0, 1.0)
    # Три канала: узор + сдвиги оттенка, чтобы класс был виден и по цвету.
    channels = [
        np.clip(gray * tint, 0, 1)
        for tint in (1.0, 0.6 + 0.4 * ((fine // 10) % 2), 0.6 + 0.4 * (fine % 2))
    ]
    coarse = fine // 5  # 0..19, как у настоящих CIFAR-100
    return bytes([coarse, fine]) + b"".join(
        (channel * 255).astype(np.uint8).tobytes() for channel in channels
    )


def main() -> int:
    if len(sys.argv) != 4:
        print("использование: gen_synthetic.py <выход.bin> <записей> [зерно]")
        return 2
    path, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(seed)
    with open(path, "wb") as out:
        for i in range(count):
            out.write(make_record(rng, i % 100))
    print(f"записано {count} записей в {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
