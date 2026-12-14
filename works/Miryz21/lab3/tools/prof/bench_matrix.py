#!/usr/bin/env python3
"""Бенчмарк ядер: матрица режимов × размеры входа (Lab 3).

Протокол: чередование конфигов внутри раундов (компенсирует дрейф частот),
ROUNDS раундов × REPEAT повторов (медиану ядра печатает сам бинарник,
CUDA-события). GPU во время прогона должен быть свободен: соседний процесс
(инференс модели, другой бенчмарк) искажает замеры.

Примеры:
  python3 tools/prof/bench_matrix.py --sizes 2048,4096
  python3 tools/prof/bench_matrix.py --sizes 8192,12288 --rounds 5
  python3 tools/prof/bench_matrix.py --sizes 4096 --modes global4,shared4
  # A/B со старым бинарём (до оптимизации) — прогоняет оба:
  python3 tools/prof/bench_matrix.py --sizes 4096 --old /path/to/submission_old

Входы: data/photo_<n>x<n>.png, при отсутствии data/synth_<n>x<n>.png
(большую синтетику генерирует tools/prof/run_big.sh <сторона>). Перед каждым
размером проверяется свободная VRAM — при нехватке размер пропускается.
"""

from __future__ import annotations

import argparse
import re
import statistics
import subprocess
import sys
from pathlib import Path

LAB3 = Path(__file__).resolve().parent.parent.parent
MODES = [
    "global",
    "shared",
    "global2",
    "shared2",
    "global3",
    "shared3",
    "global4",
    "shared4",
]


def free_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return int(out.splitlines()[0])


def once(binary: Path, img: Path, mode: str, repeat: int, out_png: Path) -> float:
    cmd = [
        str(binary),
        "--input",
        str(img),
        "--output",
        str(out_png),
        "--repeat",
        str(repeat),
        "--mode",
        mode,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{binary.name} {mode}: rc={r.returncode} {r.stderr.strip()[:200]}")
    return float(re.search(r"kernel: ([0-9.]+) ms", r.stdout).group(1))


def image_for(n: int) -> Path | None:
    for kind in ("photo", "synth"):
        p = LAB3 / "data" / f"{kind}_{n}x{n}.png"
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="бенчмарк режимов × размеры")
    ap.add_argument("--sizes", default="2048,4096", help="стороны через запятую")
    ap.add_argument("--modes", default=",".join(MODES), help="режимы через запятую")
    ap.add_argument("--rounds", type=int, default=9, help="раундов чередования")
    ap.add_argument("--repeat", type=int, default=15, help="повторов ядра на прогон")
    ap.add_argument("--old", default="", help="путь к старому бинарю (A/B)")
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    binaries: list[tuple[str, Path]] = [("new", LAB3 / "build" / "submission")]
    if args.old:
        binaries.insert(0, ("old", Path(args.old)))
    configs = [(f"{m}_{tag}", b, m) for tag, b in binaries for m in modes]
    out_png = LAB3 / "results" / "bench_matrix_tmp.png"

    for n in sizes:
        img = image_for(n)
        if img is None:
            print(f"size {n}: SKIP — нет data/photo_{n}x{n}.png / synth", file=sys.stderr)
            continue
        need = n * n * 2 // (1024 * 1024) + 400
        free = free_mib()
        if free < need:
            print(f"size {n}: SKIP — VRAM free {free} MiB < нужно ~{need} MiB")
            continue
        vals = {name: [] for name, _, _ in configs}
        try:
            once(configs[0][1], img, configs[0][2], 1, out_png)  # probe+warmup
        except Exception as e:  # noqa: BLE001
            print(f"size {n}: SKIP — probe не прошёл: {e}")
            continue
        for _ in range(args.rounds):
            for name, binary, mode in configs:
                vals[name].append(once(binary, img, mode, args.repeat, out_png))
        print(f"size {n}:")
        for name, _, _ in configs:
            v = vals[name]
            print(
                f"  {name:>14}: med={statistics.median(v):.4f} "
                f"min={min(v):.4f} mean={statistics.mean(v):.4f} "
                f"all={[round(x, 4) for x in v]}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
