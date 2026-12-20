#!/usr/bin/env python3
"""Графики отчёта lab4: сходимость и предсказания.

Скрипт сам запускает build/submission: обучение seed'ов 1–10 и прогона по
умолчанию, eval на val/test, затем два PNG в docs/images:
  - convergence.png — кривые MSE(train) по seed'ам (лог-шкала) + разброс;
  - predictions.png — предсказания против sin(x) на test (прогон по умолчанию).

Нужен python с numpy и matplotlib. Запуск (из любого каталога; скрипт сам
переходит в works/Miryz21/lab4). cuDNN — как в tests/run_tests.sh:
переменная окружения CUDNN_ROOT (префикс с include/ и lib/ внутри):
  CUDNN_ROOT=<префикс> python3 tests/make_report_plots.py
"""

import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np

matplotlib.use("Agg")  # без GUI: запись PNG в файл
import matplotlib.pyplot as plt

# cuDNN-загрузчик: та же конвенция, что в tests/run_tests.sh (CUDNN_ROOT).
_CUDNN = os.environ.get("CUDNN_ROOT", "")
if _CUDNN:
    _lib = os.path.join(_CUDNN, "lib")
    os.environ["LD_LIBRARY_PATH"] = _lib + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")

ROOT = pathlib.Path(__file__).resolve().parent.parent  # works/Miryz21/lab4
BIN = ROOT / "build" / "submission"
DATA = ROOT / "data"
IMAGES = ROOT / "docs" / "images"

SEEDS = list(range(1, 11))  # ансамбль сходимости; прогон по умолчанию отдельно
K_PARAM = 49  # float'ов в чекпоинте (param_count в config.h)


def run(args):
    """Запустить бинарник сдачи; вернуть stdout (при rc != 0 — ошибка)."""
    result = subprocess.run([str(BIN), *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{BIN} {' '.join(args)}: rc={result.returncode}\n{result.stderr}")
    return result.stdout


def read_floats(path):
    """По одному числу на строку."""
    with open(path, encoding="utf-8") as f:
        return [float(line) for line in f]


def read_train(path):
    """Пары 'x y' из train.txt."""
    with open(path, encoding="utf-8") as f:
        return [tuple(map(float, line.split())) for line in f]


def mse_against_sin(x_path, pred_path):
    """MSE предсказаний против sin(x) — та же логика, что в check_mse.py."""
    xs = read_floats(x_path)
    ps = read_floats(pred_path)
    return sum((p - math.sin(x)) ** 2 for x, p in zip(xs, ps)) / len(xs)


def train_and_eval(seed, workdir):
    """Обучение на train.txt + eval val/test. seed=None — прогон по умолчанию.

    Возвращает: кривую лога, MSE val/test, веса чекпоинта,
    предсказания на тесте.
    """
    train_args = [
        "--mode",
        "train",
        "--input",
        str(DATA / "train.txt"),
        "--output",
        str(workdir / "model.ckpt"),
    ]
    if seed is not None:
        train_args[2:2] = ["--seed", str(seed)]
    log = run(train_args)
    curve = [
        (int(m[0]), float(m[1])) for m in re.findall(r"Эпоха (\d+)/\d+: MSE=([-+0-9.eE]+)", log)
    ]
    # eval читает model.ckpt из каталога --input: кладём x рядом с чекпоинтом.
    shutil.copy(DATA / "val.txt", workdir / "val.txt")
    shutil.copy(DATA / "test.txt", workdir / "test.txt")
    run(["--input", str(workdir / "val.txt"), "--output", str(workdir / "pred_val.txt")])
    run(["--input", str(workdir / "test.txt"), "--output", str(workdir / "pred_test.txt")])
    with open(workdir / "model.ckpt", "rb") as f:
        blob = f.read()
    if len(blob) != 4 * K_PARAM:
        raise RuntimeError(f"размер чекпоинта {len(blob)} != {4 * K_PARAM} байт")
    return {
        "seed": seed,
        "curve": curve,
        "val_mse": mse_against_sin(workdir / "val.txt", workdir / "pred_val.txt"),
        "test_mse": mse_against_sin(workdir / "test.txt", workdir / "pred_test.txt"),
        "weights": np.frombuffer(blob, dtype="<f4").astype(np.float64),
        "pred_test": read_floats(workdir / "pred_test.txt"),
    }


def plot_convergence(results, default):
    """G1: кривые MSE на обучающей выборке по seed'ам, лог-шкала, разброс."""
    epochs = [e for e, _ in results[0]["curve"]]
    curves = np.array([[m for _, m in r["curve"]] for r in results])
    mean = curves.mean(axis=0)
    std = curves.std(axis=0)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for r in results:
        ax.plot(epochs, [m for _, m in r["curve"]], color="gray", alpha=0.30, lw=1)
    ax.fill_between(
        epochs,
        np.maximum(mean - std, 1e-6),
        mean + std,
        color="tab:blue",
        alpha=0.15,
        label="средняя ± разброс (10 seed'ов)",
    )
    ax.plot(epochs, mean, color="tab:blue", lw=1.5, label="средняя по 10 seed'ам")
    d_epochs = [e for e, _ in default["curve"]]
    d_mse = [m for _, m in default["curve"]]
    ax.plot(
        d_epochs,
        d_mse,
        color="tab:red",
        lw=2,
        label=f"по умолчанию (seed 42): MSE на тесте={default['test_mse']:.5f}",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("MSE на обучающей выборке (точка каждые 10 эпох)")
    ax.set_title("Сходимость: mini-batch SGD (lr=0.01, батч=64, 1000 эпох)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = IMAGES / "convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_predictions(default, const_mse):
    """G2: предсказания против sin(x) на test; худшие точки отмечены."""
    xs = read_floats(DATA / "test.txt")
    pred = default["pred_test"]
    sin = [math.sin(x) for x in xs]
    errs = [abs(p - s) for p, s in zip(pred, sin)]
    worst = sorted(range(len(xs)), key=lambda i: -errs[i])[:3]
    r2 = 1.0 - default["test_mse"] / const_mse
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(xs, sin, "k--", lw=1.5, label="sin(x)")
    ax.plot(
        xs,
        pred,
        color="tab:blue",
        lw=1.5,
        label=f"предсказания (seed 42): MSE={default['test_mse']:.5f}, R²={r2:.3f}",
    )
    ax.scatter(
        [xs[i] for i in worst],
        [pred[i] for i in worst],
        color="tab:red",
        zorder=5,
        label="худшие точки (края ±π)",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Качество на тестовой выборке: предсказания против sin(x)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = IMAGES / "predictions.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    os.chdir(ROOT)
    if not BIN.exists():
        print(f"FAIL: {BIN} не собран — cmake --build build --target submission")
        return 1
    IMAGES.mkdir(parents=True, exist_ok=True)
    train = read_train(DATA / "train.txt")
    x_test = read_floats(DATA / "test.txt")

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = pathlib.Path(tmp)
        for seed in SEEDS:
            work = tmpdir / f"s{seed}"
            work.mkdir()
            results.append(train_and_eval(seed, work))
            print(
                f"seed {seed:>2}: val={results[-1]['val_mse']:.6f} "
                f"test={results[-1]['test_mse']:.6f}"
            )
        default_work = tmpdir / "default"
        default_work.mkdir()
        default = train_and_eval(None, default_work)
        print(
            f"по умолчанию (seed 42): val={default['val_mse']:.6f} test={default['test_mse']:.6f}"
        )

        # Константный прогноз по обучающим y (эталон сравнения, строка 32).
        c = sum(p[1] for p in train) / len(train)
        const_mse = sum((c - math.sin(x)) ** 2 for x in x_test) / len(x_test)

        paths = [
            plot_convergence(results, default),
            plot_predictions(default, const_mse),
        ]
    for p in paths:
        print(f"сохранён: {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
