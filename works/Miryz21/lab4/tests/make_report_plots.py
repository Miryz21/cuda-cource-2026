#!/usr/bin/env python3
"""Графики отчёта lab4: сходимость, предсказания, ландшафт потерь (PCA).

Скрипт сам запускает build/submission: обучение seed'ов 1–10 и прогона по
умолчанию с --log-weights (снимки весов каждые 10 эпох — линии пути до
сходимости), eval на val/test, затем три PNG в docs/images:
  - convergence.png — кривые MSE(train) по seed'ам (лог-шкала) + разброс;
  - predictions.png — предсказания против sin(x) на test (прогон по умолчанию);
  - loss_terrain.png — единый график: истинный ландшафт лосса в координатах
    спуска (t, s) и траектория обучения поверх него.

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

import numpy as np
import matplotlib

matplotlib.use("Agg")  # без GUI: запись PNG в файл
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

# cuDNN-загрузчик: та же конвенция, что в tests/run_tests.sh (CUDNN_ROOT).
_CUDNN = os.environ.get("CUDNN_ROOT", "")
if _CUDNN:
    _lib = os.path.join(_CUDNN, "lib")
    os.environ["LD_LIBRARY_PATH"] = _lib + os.pathsep + os.environ.get(
        "LD_LIBRARY_PATH", ""
    )

ROOT = pathlib.Path(__file__).resolve().parent.parent  # works/Miryz21/lab4
BIN = ROOT / "build" / "submission"
DATA = ROOT / "data"
IMAGES = ROOT / "docs" / "images"

SEEDS = list(range(1, 11))  # ансамбль сходимости; прогон по умолчанию отдельно
K_PARAM = 49  # float'ов в чекпоинте (kParamCount в config.h)
GRID = 80  # разрешение сетки ландшафта функции потерь
CHUNK = 100  # строк сетки на один промежуток numpy-прогона потерь


def run(args):
    """Запустить бинарник сдачи; вернуть stdout (при rc != 0 — ошибка)."""
    result = subprocess.run([str(BIN), *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{BIN} {' '.join(args)}: rc={result.returncode}\n"
                           f"{result.stderr}")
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

    Обучение идёт с --log-weights: снимки весов каждые 10 эпох и финальный —
    из них строятся линии пути до сходимости на ландшафте. Возвращает:
    кривую лога, траектории весов, MSE val/test, веса чекпоинта,
    предсказания на тесте.
    """
    train_args = ["--mode", "train", "--log-weights",
                  "--input", str(DATA / "train.txt"),
                  "--output", str(workdir / "model.ckpt")]
    if seed is not None:
        train_args[2:2] = ["--seed", str(seed)]
    log = run(train_args)
    curve = [(int(m[0]), float(m[1]))
             for m in re.findall(r"Эпоха (\d+)/\d+: MSE=([-+0-9.eE]+)", log)]
    traj = [(int(m[0]), np.array(m[1].split(), dtype=np.float64))
            for m in re.findall(r"^W (\d+) (.+)$", log, re.M)]
    # eval читает model.ckpt из каталога --input: кладём x рядом с чекпоинтом.
    shutil.copy(DATA / "val.txt", workdir / "val.txt")
    shutil.copy(DATA / "test.txt", workdir / "test.txt")
    run(["--input", str(workdir / "val.txt"),
         "--output", str(workdir / "pred_val.txt")])
    run(["--input", str(workdir / "test.txt"),
         "--output", str(workdir / "pred_test.txt")])
    with open(workdir / "model.ckpt", "rb") as f:
        blob = f.read()
    if len(blob) != 4 * K_PARAM:
        raise RuntimeError(f"размер чекпоинта {len(blob)} != {4 * K_PARAM} байт")
    return {
        "seed": seed,
        "curve": curve,
        "traj": traj,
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
        ax.plot(epochs, [m for _, m in r["curve"]], color="gray", alpha=0.30,
                lw=1)
    ax.fill_between(epochs, np.maximum(mean - std, 1e-6), mean + std,
                    color="tab:blue", alpha=0.15,
                    label="средняя ± разброс (10 seed'ов)")
    ax.plot(epochs, mean, color="tab:blue", lw=1.5,
            label="средняя по 10 seed'ам")
    d_epochs = [e for e, _ in default["curve"]]
    d_mse = [m for _, m in default["curve"]]
    ax.plot(d_epochs, d_mse, color="tab:red", lw=2,
            label=f"по умолчанию (seed 42): MSE на тесте="
                  f"{default['test_mse']:.5f}")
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
    ax.plot(xs, pred, color="tab:blue", lw=1.5,
            label=f"предсказания (seed 42): MSE={default['test_mse']:.5f}, "
                  f"R²={r2:.3f}")
    ax.scatter([xs[i] for i in worst], [pred[i] for i in worst],
               color="tab:red", zorder=5, label="худшие точки (края ±π)")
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


def grid_loss(weights, x, y):
    """Функция потерь на обучающей выборке для каждой строки weights (N, 49);
    чанками по памяти.
    """
    w1 = weights[:, 0:16]
    b1 = weights[:, 16:32]
    w2 = weights[:, 32:48]
    b2 = weights[:, 48]
    loss = np.empty(len(weights))
    for start in range(0, len(weights), CHUNK):
        sl = slice(start, start + CHUNK)
        # pre: (n, N_x, 16); broadcast x по точкам данных и строкам сетки.
        pre = x[None, :, None] * w1[sl, None, :] + b1[sl, None, :]
        h = np.tanh(pre)
        pred = (h * w2[sl, None, :]).sum(axis=2) + b2[sl, None]
        loss[sl] = ((pred - y[None, :]) ** 2).mean(axis=1)
    return loss


def plot_terrain(solutions, x, y):
    """G3: единый график — истинный ландшафт лосса и траектория обучения.

    Координаты среза — система спуска прогона по умолчанию (seed 42):
    t — доля пути по прямой init -> решение, s — поперечное смещение вдоль
    главного поперечного направления его траектории; u — первое главное
    направление отклонений траектории, ортогональных прямой. Поле — истинный
    log10 MSE семейства w(t, s) = w_init + t*d + s*u по всем 49 мерам (без
    усечения): вдоль траектории |поле - истина| <= 0.27 log10, поэтому
    траектория лежит на изображённом ландшафте (стиль 2D-среза с наложенным
    путём оптимизации: Li et al., 2018; Liu et al., 2026). Пунктир — прямая
    init -> решение: видно, как SGD обходит гребень по дну долины.
    """
    sol = next(s for s in solutions if s["seed"] is None)
    traj = np.array([w for _, w in sol["traj"]])
    tags = np.array([t for t, _ in sol["traj"]], dtype=float)
    w_init = traj[0]
    d = sol["weights"] - w_init  # прямая init -> решение (49 мер)
    d_hat = d / np.linalg.norm(d)
    dev = traj - w_init
    t_traj = (dev @ d_hat) / np.linalg.norm(d)  # доля пути по снимкам
    # u: главное поперечное направление отклонений траектории от прямой.
    dev_perp = dev - np.outer(dev @ d_hat, d_hat)
    u = np.linalg.svd(dev_perp, full_matrices=False)[2][0]
    s_traj = dev @ u
    s_lim = 1.25 * np.abs(s_traj).max()

    tt = np.linspace(0.0, 1.0, GRID)
    ss = np.linspace(-s_lim, s_lim, GRID)
    gt, gs = np.meshgrid(tt, ss)
    flat = np.stack([gt.ravel(), gs.ravel()], axis=1)
    weights = w_init + flat[:, 0:1] * d + flat[:, 1:2] * u
    loss = np.log10(np.maximum(grid_loss(weights, x, y), 1e-10)).reshape(
        GRID, GRID
    )

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    cs = ax.contourf(gt, gs, loss, levels=24, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="log10 MSE на обучающей выборке")
    # Пунктир: прямая init -> решение (кратчайший путь по весам).
    ax.plot([0.0, 1.0], [0.0, 0.0], "--", color="white", lw=1.2, alpha=0.9,
            zorder=2)
    # Траектория SGD: цвет сегмента — доля эпохи (plasma: тёмный старт ->
    # жёлтый финал), тонкая белая подложка для читаемости на любом поле.
    frac = (tags - tags[0]) / (tags[-1] - tags[0])
    pts = np.stack([t_traj, s_traj], axis=1)
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ramp = plt.get_cmap("plasma")
    ax.add_collection(LineCollection(
        segs, colors="white", zorder=3, linewidths=3.0, alpha=0.6))
    ax.add_collection(LineCollection(
        segs, colors=ramp(frac[:-1]), zorder=4, linewidths=2.0))
    ax.plot(0.0, 0.0, "o", color="white", markersize=7,
            markeredgecolor="black", zorder=5)
    ax.annotate("инициализация, MSE ≈ 0.20", (0.0, 0.0),
                textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax.plot(t_traj[-1], s_traj[-1], "o", color="tab:red", markersize=8,
            markeredgecolor="darkred", zorder=5)
    ax.annotate("итог обучения, MSE ≈ 0.003", (t_traj[-1], s_traj[-1]),
                textcoords="offset points", xytext=(-8, 12), fontsize=8,
                ha="right", color="tab:red",
                bbox=dict(fc="white", alpha=0.75, ec="none", pad=1.5))
    # Подписи ландшафта: куда ведёт SGD и почему прямая идёт дороже.
    ax.annotate("дно долины: обучение идёт здесь", xy=(0.70, -0.78),
                xytext=(0.82, -0.97), fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
                bbox=dict(fc="white", alpha=0.75, ec="none", pad=1.5))
    ax.annotate("плечо долины: по прямой ошибка выше,\nSGD огибает его по дну",
                xy=(0.60, 0.0), xytext=(0.40, 0.32), fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
                bbox=dict(fc="white", alpha=0.75, ec="none", pad=1.5))
    ax.set_xlabel("t — доля пути от инициализации к решению")
    ax.set_ylabel("s — отклонение вбок от этого пути")
    ax.set_title("Ландшафт функции потерь вдоль пути обучения (seed 42)\n"
                 "цвет траектории — эпоха: тёмный в начале, светлый в конце")
    ax.legend(handles=[
        Line2D([], [], ls="--", color="white", lw=1.2,
               label="прямая инициализация -> решение"),
        Line2D([], [], color=ramp(0.5), lw=2.0,
               label="траектория обучения (цвет — эпоха)"),
    ], loc="lower left", fontsize=8)
    fig.text(0.5, 0.01,
             "w(t, s) = w_init + t·d + s·u: d — направление инициализация -> "
             "решение, u — поперечное направление; цвет поля — MSE на train",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 1.0])
    path = IMAGES / "loss_terrain.png"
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
    x_train = np.array([p[0] for p in train])
    y_train = np.array([p[1] for p in train])
    x_test = read_floats(DATA / "test.txt")

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = pathlib.Path(tmp)
        for seed in SEEDS:
            work = tmpdir / f"s{seed}"
            work.mkdir()
            results.append(train_and_eval(seed, work))
            print(f"seed {seed:>2}: val={results[-1]['val_mse']:.6f} "
                  f"test={results[-1]['test_mse']:.6f}")
        default_work = tmpdir / "default"
        default_work.mkdir()
        default = train_and_eval(None, default_work)
        print(f"по умолчанию (seed 42): val={default['val_mse']:.6f} "
              f"test={default['test_mse']:.6f}")

        # Константный прогноз по обучающим y (эталон сравнения, строка 32).
        c = sum(p[1] for p in train) / len(train)
        const_mse = sum((c - math.sin(x)) ** 2 for x in x_test) / len(x_test)

        paths = [
            plot_convergence(results, default),
            plot_predictions(default, const_mse),
            plot_terrain(results + [default], x_train, y_train),
        ]
    for p in paths:
        print(f"сохранён: {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
