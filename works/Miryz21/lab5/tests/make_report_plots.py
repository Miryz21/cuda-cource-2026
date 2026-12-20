#!/usr/bin/env python3
# Графики отчёта lab5: кривые train loss и профиль шага обучения.
#
# Режимы:
#   make_report_plots.py loss <base.log> <aug.log>
#       — кривые train loss по эпохам из логов обучения (строки
#         'эпоха N/M: train loss X, lr Y'); aug.log может отсутствовать
#         (тогда строится одна кривая). Выход: docs/images/loss.png.
#   make_report_plots.py profile <до.txt> [после.txt]
#       — столбцы длительностей фаз из вывода build/profile_step (или
#         нескольких запусков). Выход: docs/images/profile.png.
#
# Нужны python с numpy и matplotlib; запуск из works/Miryz21/lab5:
#   python3 tests/make_report_plots.py loss /path/train_base.log /path/train_aug.log
#   python3 tests/make_report_plots.py profile /path/profile_before.txt

import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")  # без GUI: запись PNG в файл
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent  # works/Miryz21/lab5
IMAGES = ROOT / "docs" / "images"

EPOCH_RE = re.compile(r"^эпоха (\d+)/\d+: train loss ([\d.]+)")
PHASE_RE = re.compile(r"^(\S.*?)\s{2,}([\d.]+)\s+[\d.]+")  # имя и среднее, мс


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
    """Одна кривая train loss на лог; подписи — имена файлов."""
    plt.figure(figsize=(7, 4.5))
    for path in sources:
        epochs, losses = read_losses(path)
        plt.plot(epochs, losses, marker=".", label=path.stem)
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


def plot_profile(sources: list) -> None:
    """Сгруппированные столбцы: фаза на запуск 'до'/'после' оптимизации."""
    runs = [(path.stem, read_phases(path)) for path in sources]
    names = list(runs[0][1])
    positions = range(len(names))
    width = 0.8 / len(runs)
    plt.figure(figsize=(8, 4.5))
    for index, (label, phases) in enumerate(runs):
        values = [phases[name] for name in names]
        offset = (index - len(runs) / 2) * width + width / 2
        plt.bar([p + offset for p in positions], values, width=width, label=label)
    plt.xticks(list(positions), names, rotation=15)
    plt.ylabel("мс на шаг")
    plt.title("Профиль шага обучения по фазам")
    plt.grid(axis="y", alpha=0.3)
    if len(runs) > 1:
        plt.legend()
    plt.tight_layout()
    IMAGES.mkdir(parents=True, exist_ok=True)
    plt.savefig(IMAGES / "profile.png", dpi=150)
    plt.close()


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("loss", "profile"):
        print(__doc__)
        return 2
    sources = [pathlib.Path(arg) for arg in sys.argv[2:]]
    for path in sources:
        if not path.is_file():
            print(f"нет файла: {path}")
            return 2
    if sys.argv[1] == "loss":
        plot_losses(sources)
    else:
        plot_profile(sources)
    print(f"графики записаны в {IMAGES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
