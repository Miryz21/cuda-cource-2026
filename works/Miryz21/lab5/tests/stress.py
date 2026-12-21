#!/usr/bin/env python3
"""Стресс-тест submission против лимитов раннера lab5: <60 с на вызов,
<512 МиБ VRAM, 1024 МиБ RAM. Заодно воспроизводит проверку качества
контракта: синтетика в формате CIFAR-100 (у каждого класса свой случайный
шаблон 4x4 RGB, апскейл до 32x32, плюс гауссов шум и сдвиг; метки
равномерны), top-1 на отложенных изображениях должен давать ошибку не выше
20% ошибки константного прогноза на тех же изображениях.

Запуск (LD_LIBRARY_PATH должен указывать на библиотеки cuDNN и CUDA):
    LD_LIBRARY_PATH=<cudnn>/lib:/usr/local/cuda/lib64 \
    python3 tests/stress.py <bin> <число записей train>
"""

import os
import pathlib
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
TEMPLATE_SIZE = 4
CLASSES = 100
NOISE = 40.0  # сигма в единицах пикселя 0..255, как у короткой GPU-проверки
SHIFT = 2  # максимальный сдвиг изображения в пикселях


def fill_dataset(templates: np.ndarray, count: int, rng: np.random.Generator) -> bytes:
    """count записей: шаблон класса + шум + сдвиг; метки равномерны."""
    labels = rng.integers(0, templates.shape[0], count)
    images = templates[labels].astype(np.float32)
    images += rng.normal(0.0, NOISE, images.shape)
    for i in range(count):
        dy, dx = rng.integers(-SHIFT, SHIFT + 1, 2)
        images[i] = np.roll(images[i], (dy, dx), axis=(1, 2))
    pixels = np.clip(images, 0, 255).astype(np.uint8).reshape(count, -1)
    records = np.zeros((count, RECORD_SIZE), dtype=np.uint8)
    records[:, 0] = labels // 5  # coarse-метка 0..19, как у настоящих CIFAR-100
    records[:, 1] = labels
    records[:, 2:] = pixels
    return records.tobytes()


def quality(train_recs: bytes, eval_recs: bytes, preds_path: str) -> tuple:
    """Проверка контракта: ошибка top-1 против ошибки константного прогноза.

    Константа — самый частый класс обучающей выборки, при равенстве берётся
    меньший класс. Возвращает (точность, точность константы, класс, вердикт).
    """
    n = len(eval_recs) // RECORD_SIZE
    labels = [eval_recs[i * RECORD_SIZE + 1] for i in range(n)]
    preds = [int(line) for line in pathlib.Path(preds_path).read_text().split()]
    accuracy = sum(1 for i in range(n) if preds[i] == labels[i]) / n
    counts: dict = {}
    for i in range(len(train_recs) // RECORD_SIZE):
        label = train_recs[i * RECORD_SIZE + 1]
        counts[label] = counts.get(label, 0) + 1
    top = max(counts.values())
    const_class = min(label for label, c in counts.items() if c == top)
    const_accuracy = sum(1 for label in labels if label == const_class) / n
    error, const_error = 1.0 - accuracy, 1.0 - const_accuracy
    return accuracy, const_accuracy, const_class, error <= 0.2 * const_error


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
    preds_txt = os.path.join(workdir, "preds.txt")
    checkpoint = os.path.join(workdir, "model.ckpt")
    # Один поток ГСЧ: сначала шаблоны классов, затем train и eval. Шаблоны
    # у двух наборов общие (класс — это шаблон), а выборки независимы: при
    # общем зерне eval оказывается подмножеством train и «качество» меряет
    # запоминание, а не обобщение.
    rng = np.random.default_rng(42)
    small = rng.uniform(0.0, 255.0, (CLASSES, 3, TEMPLATE_SIZE, TEMPLATE_SIZE))
    templates = small.repeat(IMAGE_SIZE // TEMPLATE_SIZE, axis=2).repeat(
        IMAGE_SIZE // TEMPLATE_SIZE, axis=3
    )
    train_recs = fill_dataset(templates, count, rng)
    eval_recs = fill_dataset(templates, count // 2, rng)
    pathlib.Path(train_bin).write_bytes(train_recs)
    pathlib.Path(eval_bin).write_bytes(eval_recs)

    results = []
    code, seconds, vram, ram = run_monitored(
        [binary, "--mode", "train", "--input", train_bin, "--output", checkpoint]
    )
    results.append(("train", code, seconds, vram, ram))
    if code == 0:
        code, seconds, vram, ram = run_monitored(
            [binary, "--input", eval_bin, "--output", preds_txt]
        )
        results.append(("eval", code, seconds, vram, ram))

    ok = True
    for name, code, seconds, vram, ram in results:
        print(
            f"{name}: код {code}, {seconds:.1f} с, VRAM пик {vram:.0f} МиБ, RSS пик {ram:.0f} МиБ"
        )
        ok = ok and code == 0 and seconds < LIMIT_SECONDS
        ok = ok and vram < LIMIT_VRAM_MIB and ram < LIMIT_RAM_MIB
    print("лимиты:", "в порядке" if ok else "ПРЕВЫШЕНИЕ ЛИМИТОВ")

    quality_ok = False
    if results[-1][1] == 0:
        accuracy, const_accuracy, const_class, quality_ok = quality(
            train_recs, eval_recs, preds_txt
        )
        verdict = "проходит" if quality_ok else "ПАДАЕТ"
        print(
            f"качество: top-1 {100 * accuracy:.1f}% против константы "
            f"{100 * const_accuracy:.1f}% (класс {const_class}): "
            f"ошибка {100 * (1 - accuracy):.1f}% "
            f"<= 20% * {100 * (1 - const_accuracy):.1f}% "
            f"= {20 * (1 - const_accuracy):.1f}% — {verdict}"
        )
    return 0 if ok and quality_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
