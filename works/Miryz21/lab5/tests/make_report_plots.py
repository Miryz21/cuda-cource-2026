#!/usr/bin/env python3
# Графики отчёта lab5: кривые train loss и профиль шага обучения.
#
# Режимы:
#   make_report_plots.py loss <источник>...
#       — кривые train loss по эпохам из логов обучения (строки
#         'эпоха N/M: train loss X, lr Y'). Источник: путь или
#         'подпись=путь'; без подписи используется имя файла.
#         Выход: docs/images/loss.png.
#   make_report_plots.py profile <источник>...
#       — длительности фаз и доли шага из вывода build/profile_step (один
#         или два запуска 'до'/'после' оптимизации). Выход:
#         docs/images/profile.png.
#
# Нужны python с numpy и matplotlib; запуск из works/Miryz21/lab5:
#   python3 tests/make_report_plots.py loss \
#     "без аугментации, lr 0.01"=/path/train_base.log \
#     "с аугментацией, lr 0.005"=/path/train_aug.log
#   python3 tests/make_report_plots.py profile \
#     "до"=/path/profile_before.txt "после"=/path/profile_after.txt

import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")  # без GUI: запись PNG в файл
import matplotlib.pyplot as plt
from matplotlib import patches

ROOT = pathlib.Path(__file__).resolve().parent.parent  # works/Miryz21/lab5
IMAGES = ROOT / "docs" / "images"

EPOCH_RE = re.compile(r"^эпоха (\d+)/\d+: train loss ([\d.]+)")
PHASE_RE = re.compile(r"^(\S.*?)\s{2,}([\d.]+)\s+[\d.]+")  # имя и среднее, мс


def parse_source(arg: str) -> tuple:
    """Аргумент '<подпись>=<путь>' или '<путь>'; подпись по умолчанию — имя файла."""
    if "=" in arg:
        label, _, path = arg.partition("=")
        return label, pathlib.Path(path)
    path = pathlib.Path(arg)
    return path.stem, path


def read_losses(path: pathlib.Path) -> list:
    """Номер эпохи и train loss из лога обучения."""
    epochs, losses = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = EPOCH_RE.match(line)
        if match:
            epochs.append(int(match.group(1)))
            losses.append(float(match.group(2)))
    if not epochs:
        raise ValueError(f"в {path} нет строк 'эпоха N/M: train loss X'")
    return epochs, losses


def plot_losses(sources: list) -> None:
    """Одна кривая train loss на источник; в легенде — подписи кривых."""
    plt.figure(figsize=(7, 4.5))
    for label, path in sources:
        epochs, losses = read_losses(path)
        plt.plot(epochs, losses, marker=".", label=label)
    plt.xlabel("эпоха")
    plt.ylabel("train loss")
    plt.title("Сходимость обучения: train loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    IMAGES.mkdir(parents=True, exist_ok=True)
    plt.savefig(IMAGES / "loss.png", dpi=150)
    plt.close()


def read_phases(path: pathlib.Path) -> dict:
    """Имя фазы и средняя длительность (мс) из вывода profile_step."""
    phases = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = PHASE_RE.match(line)
        if match and match.group(1) not in ("фаза", "шаг всего"):
            phases[match.group(1)] = float(match.group(2))
    if not phases:
        raise ValueError(f"в {path} нет таблицы фаз profile_step")
    return phases


def read_total(path: pathlib.Path) -> float:
    """Суммарная длительность шага (мс) из вывода profile_step."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("шаг всего"):
            return float(line.split()[2])
    raise ValueError(f"в {path} нет строки 'шаг всего'")


def plot_profile(sources: list) -> None:
    """Профиль шага: длительности фаз (слева) и доли шага (справа).

    Один или два запуска 'до'/'после' оптимизации: у каждой фазы столбики
    запусков стоят рядом с подписями длительностей; справа — те же данные в
    процентах (стек 100%), фазы одинакового цвета на обеих панелях.
    """
    runs = [(label, read_phases(path), read_total(path)) for label, path in sources]
    names = list(runs[0][1])
    phase_colors = matplotlib.colormaps["tab10"].colors[: len(names)]
    run_colors = ["#98a4b3", "#3b6dbf"]  # 'до' — серый, 'после' — синий
    fig, (ax_time, ax_share) = plt.subplots(
        1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1.0]}
    )

    # Левая панель: сгруппированные горизонтальные столбцы длительностей.
    ypos = list(range(len(names)))[::-1]  # первая фаза сверху
    bar_height = 0.36
    longest = max(total for _, _, total in runs)
    for run_index, (label, phases, total) in enumerate(runs):
        offset = (run_index - (len(runs) - 1) / 2) * (bar_height + 0.08)
        color = run_colors[run_index % len(run_colors)]
        for position, (y, name) in enumerate(zip(ypos, names)):
            value = phases[name]
            ax_time.barh(
                y + offset,
                value,
                height=bar_height,
                color=color,
                label=label if position == 0 else None,
            )
            ax_time.text(
                value + longest * 0.012, y + offset, f"{value:.3f}", va="center", fontsize=8
            )
    ax_time.set_yticks(ypos)
    ax_time.set_yticklabels(names, fontsize=9)
    ax_time.set_xlim(0, longest * 1.16)
    ax_time.set_xlabel("мс на шаг")
    ax_time.set_title("Длительности фаз")
    ax_time.grid(axis="x", alpha=0.3)
    ax_time.legend(loc="upper right", fontsize=8.5, frameon=False)
    totals = " · ".join(f"{label} — {total:.3f} мс" for label, _, total in runs)
    ax_time.text(
        0.99, 0.02, f"шаг всего: {totals}", transform=ax_time.transAxes, ha="right", fontsize=8.5
    )

    # Правая панель: стек 100% — структура шага по фазам; порядок запусков
    # совпадает с подписьми осей (первый запуск снизу, как и на левой панели).
    for run_index, (label, phases, total) in enumerate(runs):
        y = run_index
        cumulative = 0.0
        for phase_index, name in enumerate(names):
            share = 100.0 * phases[name] / total
            ax_share.barh(
                y,
                share,
                left=cumulative,
                height=0.55,
                color=phase_colors[phase_index],
                edgecolor="white",
                linewidth=0.5,
            )
            if share >= 5.0:
                ax_share.text(
                    cumulative + share / 2,
                    y,
                    f"{share:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white",
                )
            cumulative += share
    ax_share.set_yticks(range(len(runs)))
    ax_share.set_yticklabels([label for label, _, _ in runs], fontsize=9)
    ax_share.set_xlim(0, 100)
    ax_share.set_xlabel("доля шага, %")
    ax_share.set_title("Структура шага по фазам")

    handles = [patches.Patch(color=color, label=name) for color, name in zip(phase_colors, names)]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=len(names),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "profile.png", dpi=150)
    plt.close(fig)


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("loss", "profile"):
        print(__doc__)
        return 2
    sources = []
    for arg in sys.argv[2:]:
        label, path = parse_source(arg)
        if not path.is_file():
            print(f"нет файла: {path}")
            return 2
        sources.append((label, path))
    if sys.argv[1] == "loss":
        plot_losses(sources)
    else:
        plot_profile(sources)
    print(f"графики записаны в {IMAGES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
