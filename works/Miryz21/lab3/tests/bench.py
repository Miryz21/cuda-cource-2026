#!/usr/bin/env python3
"""Замеры времени фильтра Lab 3 (только ядро) на нескольких разрешениях.

Берёт настоящие фотографии из набора scikit-image (снимки NASA, public
domain): astronaut 512², moon 1024², chelsea 2048², coffee 4096²
(astronaut — RGB, остальные — grayscale; LANCZOS-апскейл до нужного
размера). Без scikit-image — фолбэк на синтетику (шум + градиенты +
детали). Запускает submission во всех восьми режимах (четыре метода ×
naive/tiled: global / global2 / global3 / global4 / shared / shared2 /
shared3 / shared4) с разными тайлами и собирает медиану времени ядра в
results/timing.csv.
"""

import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SUB = ROOT / "build" / "submission"


# настоящие фото: базовое изображение scikit-image на каждое разрешение
PHOTOS = {512: "astronaut", 1024: "moon", 2048: "chelsea", 4096: "coffee"}


def real_photo(w: int, h: int) -> Path | None:
    try:
        from skimage import data as skdata
    except ImportError:
        return None
    arr = getattr(skdata, PHOTOS[w])()
    img = Image.fromarray(arr)  # RGB (astronaut/chelsea/coffee) или L (moon)
    s = min(img.size)  # центральный квадрат, без искажения пропорций
    x0 = (img.width - s) // 2
    y0 = (img.height - s) // 2
    img = img.crop((x0, y0, x0 + s, y0 + s)).resize((w, h), Image.LANCZOS)
    path = DATA / f"photo_{w}x{h}.png"
    img.save(path)
    return path


def make_photo(w: int, h: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 6.0, w, dtype=np.float64)
    y = np.linspace(0, 4.0, h, dtype=np.float64)[:, None]
    base = 110 + 55 * np.outer(np.cos(y * 0.8), np.sin(x)) + 40 * ((x * 9) % 1)[None, :]
    noise = rng.normal(0, 12, (h, w))
    arr = np.clip(base + noise, 0, 255)
    # мелкая структура, которую видно фильтру: яркие горизонтальные и тёмные
    # вертикальные линии
    arr[4::23, :] = np.clip(arr[4::23, :] + 70, 0, 255)
    arr[:, 5::31] = np.clip(arr[:, 5::31] - 60, 0, 255)
    path = DATA / f"photo_{w}x{h}.png"
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)
    return path


def run(img: Path, mode: str, tile: tuple[int, int] | None) -> tuple[float, float]:
    cmd = [str(SUB), "--input", str(img), "--output", str(RESULTS / "bench.png"), "--repeat", "15"]
    cmd += ["--mode", mode]
    if mode in ("shared", "shared2"):
        assert tile is not None
        cmd += ["--tile-w", str(tile[0]), "--tile-h", str(tile[1])]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    kernel = float(re.search(r"kernel: ([0-9.]+) ms", text).group(1))
    h2d = float(re.search(r"h2d: ([0-9.]+) ms", text).group(1))
    return kernel, h2d


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    sizes = [(512, 512), (1024, 1024), (2048, 2048), (4096, 4096)]
    tiles_shared = [(16, 16), (32, 16), (32, 32), (64, 16), (128, 8)]
    tiles_shared2 = [(32, 32), (64, 16), (64, 32), (128, 16)]

    rows: list[dict[str, float | str]] = []
    for w, h in sizes:
        img = real_photo(w, h)
        if img is None:
            img = make_photo(w, h, seed=7)
        cfgs: list[tuple[str, tuple[int, int] | None]] = [
            ("global", None),
            ("global2", None),
            ("global3", None),
            ("shared3", None),
            ("global4", None),
            ("shared4", None),
        ]
        cfgs += [("shared", t) for t in tiles_shared]
        cfgs += [("shared2", t) for t in tiles_shared2]
        for mode, tile in cfgs:
            kernel_ms, h2d_ms = run(img, mode, tile)
            rows.append(
                {
                    "w": w,
                    "h": h,
                    "mode": mode,
                    "tile_w": tile[0] if tile else 0,
                    "tile_h": tile[1] if tile else 0,
                    "kernel_ms": kernel_ms,
                    "h2d_ms": h2d_ms,
                }
            )
            print(f"{w}x{h} {mode} {tile} kernel={kernel_ms:.3f} ms h2d={h2d_ms:.3f} ms")

    out = RESULTS / "timing.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Итог: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
