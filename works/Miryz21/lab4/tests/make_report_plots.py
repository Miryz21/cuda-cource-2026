#!/usr/bin/env python3
"""Графики отчёта lab4: сходимость, предсказания, ландшафт потерь (PCA).

Скрипт сам запускает build/submission: обучение seed'ов 1–10 и прогона по
умолчанию с --log-weights (снимки весов каждые 10 эпох — линии пути до
сходимости), eval на val/test, затем три PNG в docs/images:
  - convergence.png — кривые MSE(train) по seed'ам (лог-шкала) + разброс;
  - predictions.png — предсказания против sin(x) на test (прогон по умолчанию);
  - loss_terrain.png — истинный лосс вдоль спуска init->решение (t, s) +
    2D-срез пространства весов с траекториями, окрашенными по эпохам.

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
    """G3: два взгляда на пространство весов и лосс.

    Левая панель — истинный лосс (все 49 мер, без усечения) прогона по
    умолчанию в координатах спуска: t — доля пути init -> решение, s —
    поперечное смещение вдоль главного поперечного направления траектории;
    поверх поверхности проложена сама траектория обучения. Правая панель —
    2D-срез лосса через центроид траекторий всех прогонов вдоль PC1/PC2
    (PCA по снимкам весов --log-weights, Goodfellow et al., 2015), траектории
    окрашены по эпохам (белый старт -> тёмный финал); реконструкция усечённая,
    абсолютные значения поля завышены.
    """
    wmat = np.array([s["weights"] for s in solutions])
    traj_all = np.vstack(
        [np.array([w for _, w in s["traj"]]) for s in solutions])
    center = traj_all.mean(axis=0)
    _, _, vt = np.linalg.svd(traj_all - center, full_matrices=False)
    coords = (wmat - center) @ vt[:2].T
    proj_all = (traj_all - center) @ vt[:2].T

    lim = 2.5 * proj_all.std(axis=0)
    p1 = np.linspace(-lim[0], lim[0], GRID)
    p2 = np.linspace(-lim[1], lim[1], GRID)
    g1, g2 = np.meshgrid(p1, p2)
    flat = np.stack([g1.ravel(), g2.ravel()], axis=1)
    weights = center[None, :] + flat @ vt[:2]
    loss = np.log10(np.maximum(grid_loss(weights, x, y), 1e-10)).reshape(
        GRID, GRID
    )

    # Левая панель: истинный лосс в координатах спуска прогона по умолчанию.
    sol = next(s for s in solutions if s["seed"] is None)
    traj = np.array([w for _, w in sol["traj"]])
    w_init = traj[0]
    d = sol["weights"] - w_init  # прямая init -> решение
    d_hat = d / np.linalg.norm(d)
    dev = traj - w_init
    t_traj = (dev @ d_hat) / np.linalg.norm(d)  # доля пути по снимкам
    # u: главное поперечное направление отклонений траектории от прямой.
    dev_perp = dev - np.outer(dev @ d_hat, d_hat)
    u = np.linalg.svd(dev_perp, full_matrices=False)[2][0]
    s_traj = dev @ u
    s_lim = 1.2 * np.abs(s_traj).max()
    tt = np.linspace(0.0, 1.0, GRID)
    ss = np.linspace(-s_lim, s_lim, GRID)
    gt, gs = np.meshgrid(tt, ss)
    flat3 = np.stack([gt.ravel(), gs.ravel()], axis=1)
    w3d = w_init + flat3[:, 0:1] * d + flat3[:, 1:2] * u
    loss3d = np.log10(
        np.maximum(grid_loss(w3d, x, y), 1e-10)).reshape(GRID, GRID)
    z_traj = np.log10(np.maximum(grid_loss(traj, x, y), 1e-10))

    fig = plt.figure(figsize=(14, 6), dpi=150)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot_surface(gt, gs, loss3d, cmap="viridis", linewidth=0,
                      alpha=0.65)  # прозрачность: линия спуска видна сквозь
    # Траектория обучения поверх поверхности: белая подложка + линия.
    ax3d.plot(t_traj, s_traj, z_traj, color="white", lw=3.0, alpha=0.8)
    ax3d.plot(t_traj, s_traj, z_traj, color="crimson", lw=1.6)
    ax3d.scatter([t_traj[0]], [s_traj[0]], [z_traj[0]], color="white",
                 s=35, edgecolors="black", depthshade=False, zorder=10)
    ax3d.text(t_traj[0], s_traj[0], z_traj[0], "init", fontsize=8,
              ha="center", va="bottom")
    ax3d.scatter([t_traj[-1]], [s_traj[-1]], [z_traj[-1]], color="tab:red",
                 s=45, edgecolors="darkred", depthshade=False, zorder=10)
    ax3d.text(t_traj[-1] - 0.02, s_traj[-1], z_traj[-1] + 0.3, "42",
              fontsize=8, color="tab:red", ha="center", va="center")
    ax3d.view_init(elev=32, azim=-65)
    ax3d.set_box_aspect((1.0, 1.0, 0.5))  # сжать по Z: наклон меньше 'режет'
    ax3d.set_xlabel("t: путь init -> решение")
    ax3d.set_ylabel("s: поперёк пути")
    ax3d.set_zlabel("log10 MSE (истинный)")
    ax3d.set_title(
        "Реальный ландшафт лосса вдоль спуска\n"
        "линия — траектория обучения seed 42",
        fontsize=10,
    )
    ax2d = fig.add_subplot(1, 2, 2)
    cs = ax2d.contourf(g1, g2, loss, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=ax2d, label="log10 MSE (срез, обучающая выборка)")
    ramp = plt.get_cmap("gray_r")  # белый старт -> тёмный финал по эпохам
    for s in solutions:
        # Траектория: проекция снимков весов; цвет сегмента — доля эпохи.
        pts = (np.array([w for _, w in s["traj"]]) - center) @ vt[:2].T
        tags = np.array([t for t, _ in s["traj"]], dtype=float)
        frac = (tags - tags[0]) / (tags[-1] - tags[0])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        is_default = s["seed"] is None
        # Белая подложка читается и на тёмном, и на светлом поле.
        ax2d.add_collection(LineCollection(
            segs, colors="white", zorder=2,
            linewidths=2.4 if is_default else 1.6, alpha=0.7))
        ax2d.add_collection(LineCollection(
            segs, colors=ramp(frac[:-1]), zorder=3,
            linewidths=1.6 if is_default else 1.0))
    for s, (c1, c2) in zip(solutions, coords):
        is_default = s["seed"] is None
        ax2d.plot(c1, c2, "o", color="tab:red" if is_default else "white",
                  markersize=8 if is_default else 6, zorder=4,
                  markeredgecolor="darkred" if is_default else "black",
                  markeredgewidth=0.8)
        ax2d.annotate("42" if is_default else str(s["seed"]), (c1, c2),
                      textcoords="offset points", xytext=(6, 6),
                      fontsize=9 if is_default else 8,
                      color="tab:red" if is_default else "black")
    ax2d.set_xlabel("PC1")
    ax2d.set_ylabel("PC2")
    ax2d.set_title("Срез лосса и траектории обучения; цвет пути — эпоха "
                   "(белый старт -> тёмный финал)")
    ax2d.legend(handles=[
        Line2D([], [], color="black", lw=1.0,
               label="траектории seed 1–10 (цвет — эпоха)"),
        Line2D([], [], color="tab:red", lw=1.6,
               label="прогон по умолчанию (seed 42)"),
    ], loc="lower left", fontsize=8)
    fig.tight_layout()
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
