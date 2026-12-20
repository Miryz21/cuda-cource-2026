#!/usr/bin/env python3
"""Подготовка CIFAR-100 к бинарному формату lab5.

Источник: https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz;
после распаковки получается каталог с файлами train, test, meta.

Выход: train.bin, val.bin, test.bin. Запись — 3074 байта: coarse-метка
(1 байт), fine-метка (1 байт), затем плоскости R, G, B по 1024 байта
(пиксели по строкам, сверху вниз и слева направо).

Разбиение: train-часть перемешивается с фиксированным seed; первые
45000 примеров идут в train, остальные 5000 — в validation; официальный
test-набор уходит в test.bin без изменений.

Печатает mean/std по каналам train-части — эти значения заносятся в
include/config.h как нормализация по умолчанию.

Коды выхода: 0 — успех; 2 — ошибка входа (нет или не читается файл,
пустая часть, метки вне диапазона).
"""

import argparse
import os
import pickle
import sys

import numpy as np

RECORD_SIZE = 3074  # 2 байта меток плюс три плоскости по 1024 байта
N_TRAIN = 45000  # примеров train после выделения validation


def fail(message: str) -> None:
    """Сообщение в stderr и выход с кодом 2."""
    print(message, file=sys.stderr)
    sys.exit(2)


def load_split(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Читает часть CIFAR-100 и возвращает (data, coarse, fine)."""
    try:
        with open(path, "rb") as handle:
            entry = pickle.load(handle, encoding="latin1")
    except (OSError, pickle.PickleError, KeyError) as error:
        fail(f"не удалось прочитать {path}: {error}")
    data = np.asarray(entry["data"], dtype=np.uint8)
    coarse = np.asarray(entry["coarse_labels"], dtype=np.uint8)
    fine = np.asarray(entry["fine_labels"], dtype=np.uint8)
    if data.ndim != 2 or data.shape[1] != 3 * 1024:
        fail(f"{path}: неожиданная форма data {data.shape}")
    if len(data) != len(coarse) or len(data) != len(fine):
        fail(f"{path}: число примеров не совпадает с числом меток")
    if fine.size == 0:
        fail(f"{path}: пустая часть")
    if int(fine.max()) > 99 or int(coarse.max()) > 19:
        fail(f"{path}: метки вне диапазона")
    return data, coarse, fine


def write_split(path: str, data: np.ndarray, coarse: np.ndarray, fine: np.ndarray) -> None:
    """Пишет одну часть выборки в бинарный формат lab5."""
    labels = np.stack([coarse, fine], axis=1)  # (N, 2): coarse, fine
    records = np.concatenate([labels, data], axis=1)  # (N, 3074)
    if records.shape[1] != RECORD_SIZE:
        fail(f"внутренняя ошибка записи: {records.shape}")
    records.tofile(path)
    print(f"сохранён: {path} ({len(data)} записей)")


def print_stats(data: np.ndarray) -> None:
    """Печатает mean/std по каналам train-части для config.h."""
    pixels = data.reshape(len(data), 3, 1024).astype(np.float64) / 255.0
    mean = pixels.mean(axis=(0, 2))  # по примерам и пикселям, каналы отдельно
    std = pixels.std(axis=(0, 2))  # деление на N, без поправки на смещение
    print("mean =", ", ".join(f"{value:.6f}" for value in mean))
    print("std  =", ", ".join(f"{value:.6f}" for value in std))


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация CIFAR-100 в бинарный формат lab5")
    parser.add_argument("--source", required=True, help="каталог с файлами train и test")
    parser.add_argument("--out", required=True, help="каталог для .bin файлов")
    parser.add_argument("--split-seed", type=int, default=42, help="seed перемешивания train-части")
    args = parser.parse_args()

    train_data, train_coarse, train_fine = load_split(os.path.join(args.source, "train"))
    test_data, test_coarse, test_fine = load_split(os.path.join(args.source, "test"))

    order = np.random.default_rng(args.split_seed).permutation(len(train_data))
    train_idx, val_idx = order[:N_TRAIN], order[N_TRAIN:]

    os.makedirs(args.out, exist_ok=True)
    write_split(
        os.path.join(args.out, "train.bin"),
        train_data[train_idx],
        train_coarse[train_idx],
        train_fine[train_idx],
    )
    write_split(
        os.path.join(args.out, "val.bin"),
        train_data[val_idx],
        train_coarse[val_idx],
        train_fine[val_idx],
    )
    write_split(os.path.join(args.out, "test.bin"), test_data, test_coarse, test_fine)
    print_stats(train_data[train_idx])


if __name__ == "__main__":
    main()
