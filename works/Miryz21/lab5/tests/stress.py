#!/usr/bin/env python3
"""Стресс-тест submission против лимитов раннера lab5: <60 с на вызов,
<512 МиБ VRAM, 1024 МиБ RAM. Генерирует синтетический датасет (100 классов —
learnable-узоры 4x4 с шумом и оттенками; train и eval с разными зернами),
запускает train и eval, опрашивает nvidia-smi и /proc, печатает пики и
вердикт по лимитам.

Запуск (LD_LIBRARY_PATH должен указывать на библиотеки cuDNN и CUDA):
    LD_LIBRARY_PATH=<cudnn>/lib:/usr/local/cuda/lib64 \
    python3 tests/stress.py <bin> <число записей train>
"""

import os
import subprocess
import sys
import tempfile
import time

import numpy as np

LIMIT_SECONDS = 60.0
LIMIT_VRAM_MIB = 512.0
LIMIT_RAM_MIB = 1024.0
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
    """Запись CIFAR-100: coarse-метка, fine-метка, плоскости R, G, B."""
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


def write_dataset(path: str, count: int, seed: int) -> None:
    """Пишет count записей синтетики в path; классы чередуются i % 100."""
    rng = np.random.default_rng(seed)
    with open(path, "wb") as out:
        for i in range(count):
            out.write(make_record(rng, i % 100))


def poll_once(pid: int, peak: dict) -> None:
    """Один опрос RSS процесса и его VRAM в nvidia-smi."""
    try:
        with open(f"/proc/{pid}/stat") as stat_file:
            rss_pages = int(stat_file.read().split()[23])
        peak["ram"] = max(peak["ram"], rss_pages * os.sysconf("SC_PAGE_SIZE") / 2**20)
    except (FileNotFoundError, IndexError, ValueError):
        return  # процесс завершился
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
            peak["vram"] = max(peak["vram"], float(parts[1]))


def run_monitored(argv: list) -> tuple:
    """Запускает команду; возвращает (код, секунды, пик VRAM, пик RSS)."""
    peak = {"vram": 0.0, "ram": 0.0}
    start = time.monotonic()
    process = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while process.poll() is None:
        poll_once(process.pid, peak)
        time.sleep(0.1)
    return process.returncode, time.monotonic() - start, peak["vram"], peak["ram"]


def main() -> int:
    if len(sys.argv) != 3:
        print("использование: stress.py <bin> <число записей train>")
        return 2
    binary, count = sys.argv[1], int(sys.argv[2])
    workdir = tempfile.mkdtemp(prefix="lab5_stress_")
    train_bin = os.path.join(workdir, "train.bin")
    eval_bin = os.path.join(workdir, "eval.bin")
    checkpoint = os.path.join(workdir, "model.ckpt")
    write_dataset(train_bin, count, 42)
    # Eval — независимая выборка: при общем зерне eval оказывается
    # подмножеством train и «качество» меряет запоминание, а не обобщение.
    write_dataset(eval_bin, count // 2, 7)

    results = []
    code, seconds, vram, ram = run_monitored(
        [binary, "--mode", "train", "--input", train_bin, "--output", checkpoint]
    )
    results.append(("train", code, seconds, vram, ram))
    if code == 0:
        code, seconds, vram, ram = run_monitored(
            [binary, "--input", eval_bin, "--output", os.path.join(workdir, "preds.txt")]
        )
        results.append(("eval", code, seconds, vram, ram))

    ok = True
    for name, code, seconds, vram, ram in results:
        print(
            f"{name}: код {code}, {seconds:.1f} с, VRAM пик {vram:.0f} МиБ, RSS пик {ram:.0f} МиБ"
        )
        ok = ok and code == 0 and seconds < LIMIT_SECONDS
        ok = ok and vram < LIMIT_VRAM_MIB and ram < LIMIT_RAM_MIB
    print("вердикт:", "в лимитах" if ok else "ПРЕВЫШЕНИЕ ЛИМИТОВ")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
