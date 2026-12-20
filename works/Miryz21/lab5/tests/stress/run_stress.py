#!/usr/bin/env python3
"""Стресс-тест submission против лимитов раннера lab5: <60 с на вызов,
<512 МиБ VRAM, 1024 МиБ RAM. Генерирует синтетический датасет
(gen_synthetic.py), запускает train и eval, опрашивает nvidia-smi и /proc,
печатает пики и вердикт по лимитам.

Запуск (LD_LIBRARY_PATH должен указывать на библиотеки cuDNN и CUDA):
    LD_LIBRARY_PATH=<cudnn>/lib:/usr/local/cuda/lib64 \
    python3 tests/stress/run_stress.py <bin> <число записей train>
"""

import os
import subprocess
import sys
import tempfile
import time

LIMIT_SECONDS = 60.0
LIMIT_VRAM_MIB = 512.0
LIMIT_RAM_MIB = 1024.0
HERE = os.path.dirname(os.path.abspath(__file__))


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
        print("использование: run_stress.py <bin> <число записей train>")
        return 2
    binary, count = sys.argv[1], int(sys.argv[2])
    workdir = tempfile.mkdtemp(prefix="lab5_stress_")
    train_bin = os.path.join(workdir, "train.bin")
    eval_bin = os.path.join(workdir, "eval.bin")
    checkpoint = os.path.join(workdir, "model.ckpt")
    for path, size in ((train_bin, count), (eval_bin, count // 2)):
        subprocess.run(
            [sys.executable, os.path.join(HERE, "gen_synthetic.py"), path, str(size), "42"],
            check=True,
            stdout=subprocess.DEVNULL,
        )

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
