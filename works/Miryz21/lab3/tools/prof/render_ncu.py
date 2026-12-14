#!/usr/bin/env python3
"""Читаемые таблицы и графики из ncu-CSV (raw-страница Nsight Compute).

root не нужен: парсит уже экспортированные results/ncu/*.csv, которые
создаёт tools/prof/run_ncu.sh (его — только под root).

    python3 tools/prof/render_ncu.py            # -> results/ncu/summary.md + PNG
    python3 tools/prof/render_ncu.py --no-charts # только таблицы

Что строится:
  * summary.md — таблица «конфиг × ключевые метрики» по размерам (канонические
    8 режимов: 4096² — <mode>, 8192² — <mode>_8192; и, если есть, развёртка
    по тайлам).
  * chart_duration.png — длительность ядра по режимам (сабплоты по размерам).
  * chart_memory.png   — трафик иерархии памяти (DRAM / global-сектора /
    shared-wavefronts) по режимам.
  * chart_stalls.png   — ста́ллы (barrier, long-scoreboard) по режимам.
  * chart_tiling.png   — развёртка по тайлам shared/shared2 (4096²).

Графики дополнительно копируются в docs/images/ — results/ не попадает в git,
а README должен ссылаться на файлы внутри репозитория.

Метрики берутся из полного набора (--set full); отсутствующие метрики
пропускаются без ошибки.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

LAB3 = Path(__file__).resolve().parent.parent.parent
NCU_DIR = LAB3 / "results" / "ncu"
IMAGES_DIR = LAB3 / "docs" / "images"

# Канонический порядок: пары global/shared по методам 1–4.
CANON_ORDER = [
    "global",
    "shared",
    "global2",
    "shared2",
    "global3",
    "shared3",
    "global4",
    "shared4",
]

# (колонка CSV, ключ, подпись, единица показа)
# Единицы: us -> мкс; MB -> МБ (1e6 байт); M -> миллионы; pct -> %; ratio -> без разм.
METRICS = [
    ("gpu__time_duration.sum", "dur", "Длительность", "us"),
    ("dram__bytes_op_read.sum", "dram_rd", "DRAM чтение", "MB"),
    ("dram__bytes_op_write.sum", "dram_wr", "DRAM запись", "MB"),
    ("lts__t_sector_hit_rate.pct", "l2_hit", "L2 hit", "pct"),
    ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "gld", "Global ld сект", "M"),
    ("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "sh_wf", "Shared wavefr", "M"),
    (
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
        "stall_bar",
        "Ста́лл barrier",
        "ratio",
    ),
    (
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
        "stall_mem",
        "Ста́лл long-sc",
        "ratio",
    ),
    ("sm__warps_active.avg.pct_of_peak_sustained_active", "occ", "Occupancy", "pct"),
    ("inst_executed", "inst", "Инструкции", "M"),
]

# Подписи колонок в markdown-таблице.
TABLE_COLS = [
    ("dur", "длит., мкс"),
    ("dram_rd", "DRAM чт, МБ"),
    ("l2_hit", "L2 hit, %"),
    ("gld", "global ld, M сект"),
    ("sh_wf", "shared, M wavefr"),
    ("stall_bar", "barrier-столл"),
    ("occ", "occupancy, %"),
    ("inst", "инстр, M"),
]


def _num(val: str) -> float:
    """'1,048,576' -> 1048576.0; пустое/битое -> nan."""
    val = (val or "").strip().replace(",", "")
    if not val:
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def _convert(raw: str, unit: str, kind: str) -> float:
    """Приводит значение к единице показа kind."""
    v = _num(raw)
    u = (unit or "").strip().lower()
    if kind == "us":
        if "ns" in u:
            return v / 1000.0
        return v
    if kind == "MB":
        # bytes -> MB (1e6); ncu: Kbyte=1e3, Mbyte=1e6, Gbyte=1e9
        if "kbyte" in u:
            return v * 1e3 / 1e6
        if "gbyte" in u:
            return v * 1e9 / 1e6
        return v
    if kind == "M":
        return v / 1e6
    return v  # pct, ratio — как есть


def parse_csv(path: Path) -> dict[str, dict]:
    """Один CSV (raw-страница) -> {ключ: значение в единицах показа}.

    Берётся первая строка значений (один профилированный запуск ядра).
    """
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        return {}
    hdr, units, vals = rows[0], rows[1], rows[2]
    idx = {name: i for i, name in enumerate(hdr)}
    out: dict[str, dict] = {}
    for col, key, _label, kind in METRICS:
        if col not in idx:
            continue
        i = idx[col]
        out[key] = _convert(
            vals[i] if i < len(vals) else "", units[i] if i < len(units) else "", kind
        )
    # имя ядра и геометрия (для подписей)
    out["_kernel"] = vals[idx["Kernel Name"]] if "Kernel Name" in idx else ""
    out["_block"] = vals[idx["Block Size"]] if "Block Size" in idx else ""
    return out


def fmt(v: float, spec: str) -> str:
    if v != v:  # nan
        return "—"
    if spec == "us":
        return f"{v:.1f}"
    if spec == "MB":
        return f"{v:.2f}"
    if spec == "M":
        return f"{v:.2f}"
    if spec == "pct":
        return f"{v:.1f}"
    return f"{v:.2f}"


def load_configs(dir_path: Path) -> dict[str, dict]:
    """{config_name: metrics} для всех *.csv в каталоге."""
    cfgs: dict[str, dict] = {}
    for p in sorted(dir_path.glob("*.csv")):
        name = p.stem
        data = parse_csv(p)
        if data:
            cfgs[name] = data
    return cfgs


def order_configs(names: list[str]) -> list[str]:
    """Канонические — в порядке методов; остальные (sweep) — по алфавиту в конец."""
    canon = [n for n in CANON_ORDER if n in names]
    rest = sorted(n for n in names if n not in CANON_ORDER)
    return canon + rest


def is_size_suffixed(name: str) -> bool:
    """True для имён вида «<канонический режим>_<размер>» (global4_8192)."""
    base, sep, suf = name.rpartition("_")
    return bool(sep) and base in CANON_ORDER and suf.isdigit()


def base_name(name: str) -> str:
    """global4_8192 -> global4; без суффикса — как есть."""
    return name.rpartition("_")[0] if is_size_suffixed(name) else name


def size_groups(names: list[str]) -> dict[int, list[str]]:
    """Канонические режимы по размерам входа: <mode> -> 4096², <mode>_<n> -> n.

    Значения — полные имена конфигов (ключи cfgs); для подписи — base_name().
    Имена развёртки по тайлам (shared_16x16 и т.п.) в группы не попадают.
    """
    groups: dict[int, list[str]] = {}
    for n in names:
        if n in CANON_ORDER:
            size = 4096
        elif is_size_suffixed(n):
            size = int(n.rpartition("_")[2])
        else:
            continue
        groups.setdefault(size, []).append(n)
    for g in groups.values():
        g.sort(key=lambda n: CANON_ORDER.index(base_name(n)))
    return groups


def md_table(
    names: list[str], cfgs: dict[str, dict], display: dict[str, str] | None = None
) -> list[str]:
    header = ["Конфиг"] + [lbl for _k, lbl in TABLE_COLS]
    sep = ["---"] * len(header)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    spec = {k: s for k, s in TABLE_COLS}
    for n in names:
        if n not in cfgs:
            continue
        row = [f"`{(display or {}).get(n, n)}`"]
        for k, _lbl in TABLE_COLS:
            row.append(fmt(cfgs[n].get(k, float("nan")), spec[k]))
        lines.append("| " + " | ".join(row) + " |")
    return lines


def make_charts(names: list[str], cfgs: dict[str, dict]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не найден — графики пропущены (таблицы строит).", file=sys.stderr)
        return []
    made: list[str] = []

    def _has_dur(n: str) -> bool:
        d = cfgs.get(n, {}).get("dur", float("nan"))
        return d == d  # != nan

    # Основные графики — канонические режимы по размерам (сабплоты: 4096²,
    # 8192², ...); чистое сравнение методов внутри каждого размера.
    groups = {s: [n for n in g if _has_dur(n)] for s, g in size_groups(names).items()}
    sizes = sorted(s for s, g in groups.items() if g)
    if not sizes:
        return made
    multi = len(sizes) > 1

    def _new_fig():
        if multi:
            fig, axes = plt.subplots(1, len(sizes), figsize=(6.4 * len(sizes), 4.2), squeeze=False)
            return fig, list(axes[0])
        fig, ax = plt.subplots(figsize=(9, 4.2))
        return fig, [ax]

    def _save(fig, path):
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        made.append(path.name)

    def _axes_setup(ax, labels, title):
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(title)

    # 1) длительность
    fig, axes = _new_fig()
    for ax, size in zip(axes, sizes):
        labels = groups[size]
        dur = [cfgs[n]["dur"] for n in labels]
        bars = ax.bar(range(len(labels)), dur, color="#4477aa")
        _axes_setup(ax, [base_name(n) for n in labels], f"{size}²")
        ax.grid(axis="y", alpha=0.3)
        for b, d in zip(bars, dur):
            ax.text(
                b.get_x() + b.get_width() / 2, d, f"{d:.1f}", ha="center", va="bottom", fontsize=8
            )
    axes[0].set_ylabel("длительность ядра, мкс")
    fig.suptitle("Собель: длительность ядра по режимам (ncu, --set full)")
    _save(fig, NCU_DIR / "chart_duration.png")

    # 2) трафик памяти: DRAM чтение (МБ) + global ld (M сект) + shared (M wavefr), log
    width = 0.27
    fig, axes = _new_fig()
    for ax, size in zip(axes, sizes):
        labels = groups[size]
        dram = [cfgs[n].get("dram_rd", float("nan")) for n in labels]
        gld = [cfgs[n].get("gld", float("nan")) for n in labels]
        shwf = [cfgs[n].get("sh_wf", float("nan")) for n in labels]
        ax.bar(
            [i - width for i in range(len(labels))],
            dram,
            width,
            label="DRAM чтение, МБ",
            color="#cc3311",
        )
        ax.bar(range(len(labels)), gld, width, label="global ld, M секторов", color="#4477aa")
        ax.bar(
            [i + width for i in range(len(labels))],
            shwf,
            width,
            label="shared, M wavefronts",
            color="#228833",
        )
        ax.set_yscale("log")
        _axes_setup(ax, [base_name(n) for n in labels], f"{size}²")
        ax.grid(axis="y", alpha=0.3, which="both")
    axes[0].set_ylabel("объём (лог. шкала)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Иерархия памяти: DRAM vs global vs shared трафик по режимам")
    _save(fig, NCU_DIR / "chart_memory.png")

    # 3) ста́ллы + occupancy
    fig, axes = _new_fig()
    for ax, size in zip(axes, sizes):
        labels = groups[size]
        bar = [cfgs[n].get("stall_bar", float("nan")) for n in labels]
        mem = [cfgs[n].get("stall_mem", float("nan")) for n in labels]
        ax.bar(
            [i - width / 2 for i in range(len(labels))],
            bar,
            width,
            label="ста́лл barrier",
            color="#4477aa",
        )
        ax.bar(
            [i + width / 2 for i in range(len(labels))],
            mem,
            width,
            label="ста́лл long-scoreboard",
            color="#cc3311",
        )
        _axes_setup(ax, [base_name(n) for n in labels], f"{size}²")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("ста́ллы на issued-inst (ratio)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Ста́ллы по режимам (ожидаемо: barrier у shared, memory у global)")
    _save(fig, NCU_DIR / "chart_stalls.png")

    # 4) Развёртка по тайлам: длительность vs размер тайла (shared / shared2).
    sweep_order = [
        "shared_16x16",
        "shared_32x16",
        "shared_32x32",
        "shared_64x16",
        "shared_128x8",
        "shared2_32x32",
        "shared2_64x32",
        "shared2_128x16",
    ]
    sweep = [n for n in sweep_order if _has_dur(n)]
    if sweep:
        from matplotlib.patches import Patch

        fig, ax = plt.subplots(figsize=(9, 4.2))
        t_labels, t_vals, t_colors = [], [], []
        for n in sweep:
            method, tile = n.split("_", 1)
            t_labels.append(f"{method}\n{tile.replace('x', '×')}")
            t_vals.append(cfgs[n]["dur"])
            t_colors.append("#4477aa" if method == "shared" else "#228833")
        xs = range(len(t_labels))
        ax.bar(list(xs), t_vals, color=t_colors)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(t_labels, fontsize=8)
        ax.set_ylabel("длительность ядра, мкс")
        ax.set_title("Развёртка по тайлам: длительность vs размер тайла (4096²)")
        ax.legend(
            handles=[
                Patch(color="#4477aa", label="shared"),
                Patch(color="#228833", label="shared2"),
            ]
        )
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = NCU_DIR / "chart_tiling.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p.name)

    return made


def main() -> int:
    ap = argparse.ArgumentParser(description="таблицы/графики из ncu-CSV")
    ap.add_argument("--no-charts", action="store_true", help="только таблицы")
    args = ap.parse_args()

    if not NCU_DIR.exists() or not list(NCU_DIR.glob("*.csv")):
        print(f"нет CSV в {NCU_DIR} — сначала: sudo bash tools/prof/run_ncu.sh", file=sys.stderr)
        return 1

    cfgs = load_configs(NCU_DIR)
    names = order_configs(list(cfgs.keys()))

    out: list[str] = []
    out.append("# Сводка ncu (Lab 3)\n")
    out.append("_Источник: `results/ncu/*.csv` (`ncu --set full`, один замерный запуск ядра)._")
    out.append("_Строит: `python3 tools/prof/render_ncu.py`._\n")

    def sweep_key(n: str):
        method, _sep, tile = n.partition("_")
        w_s, _x, h_s = tile.partition("x")
        mrank = 0 if method == "shared" else 1
        try:
            area = int(w_s) * int(h_s)
            wid = int(w_s)
        except ValueError:
            area, wid = 0, 0
        return (mrank, area, wid)

    groups = size_groups(names)
    for size in sorted(groups):
        out.append(f"## Канонические режимы, {size}²\n")
        out.extend(md_table(groups[size], cfgs, {n: base_name(n) for n in groups[size]}))
        out.append("")
    sweep = sorted(
        (n for n in names if n not in CANON_ORDER and not is_size_suffixed(n)),
        key=sweep_key,
    )
    if sweep:
        out.append("## Развёртка по тайлам (shared / shared2)\n")
        out.extend(md_table(sweep, cfgs))
        out.append("")
    summary = NCU_DIR / "summary.md"
    summary.write_text("\n".join(out), encoding="utf-8")
    print(f"таблицы: {summary}")

    if not args.no_charts:
        made = make_charts(names, cfgs)
        for m in made:
            print(f"график: {NCU_DIR / m}")
            IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(NCU_DIR / m, IMAGES_DIR / m)
            print(f"  копия для README: {IMAGES_DIR / m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
