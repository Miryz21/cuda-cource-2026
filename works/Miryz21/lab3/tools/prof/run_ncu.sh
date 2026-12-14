#!/usr/bin/env bash
# Профилирование ядер Lab 3 через ncu (Nsight Compute). Требует root:
# счётчики производительности GPU разрешены только администраторам
# (RmProfilingAdminOnly=1), без root ncu падает с ERR_NVGPUCTRPERM.
#
# Запуск:
#   sudo bash tools/prof/run_ncu.sh [--sweep] [входной.png]
#
#   --sweep   дополнительно прогнать развёртку по тайлам shared/shared2
#             (8 конфигов, +3–5 мин). Без флага — только 8 канонических режимов.
#   --big     8 режимов на трёх размерах: 4096² (фото), 8192² и 12288²
#             (синтетика data/synth_*, +15–20 мин); имена отчётов <mode>,
#             <mode>_8192, <mode>_12288. Перед большим размером — проверка
#             свободной VRAM (при нехватке размер пропускается).
#   входной   по умолчанию data/photo_4096x4096.png (кофе 4096²).
#
# Нужен ncu 12.8+: в CUDA 12.4 CUPTI не поддерживает sm_120 (RTX 50xx).
# Скрипт сам берёт самый свежий ncu из /opt/nvidia/nsight-compute/
# (в системе стоит 2026.4.1).
#
# ВАЖНО про формат отчёта: ncu 2026.x пишет сжатый отчёт <name>.ncu-repz
# (не старый <name>.ncu-rep). Скрипт перед каждым конфигом удаляет оба
# варианта и после экспорта импортирует тот файл, который реально создан.
#
# На каждом конфиге профилируется один замерный запуск ядра (прогрев
# пропускается), полный набор метрик (--set full): длительность, DRAM/L2,
# обращения global и shared, ста́ллы (barrier), occupancy, число инструкций.
# Экспорт на каждый конфиг <name>:
#   results/ncu/<name>.ncu-repz — открыть в GUI Nsight Compute
#   results/ncu/<name>.csv      — raw-страница, все метрики (для таблиц README)
#
# Читаемые таблицы и графики из CSV строит tools/prof/render_ncu.py
# (для него root НЕ нужен):  python3 tools/prof/render_ncu.py
#
# Время: ~15–30 с на конфиг. Запускайте на свободном GPU — соседний процесс
# (инференс, другой бенчмарк) искажает замеры.
set -uo pipefail
cd "$(dirname "$0")/../.."

SWEEP=0
BIG=0
IMG=""
for arg in "$@"; do
  case "$arg" in
    --sweep) SWEEP=1 ;;
    --big) BIG=1 ;;
    -*) echo "неизвестный флаг: $arg" >&2; exit 2 ;;
    *) IMG="$arg" ;;
  esac
done
IMG="${IMG:-data/photo_4096x4096.png}"
OUT=results/ncu
mkdir -p "$OUT"

if [[ "$(id -u)" != 0 ]]; then
  echo "нужен root (счётчики только администраторам):" >&2
  echo "  sudo bash tools/prof/run_ncu.sh [--sweep]" >&2
  exit 1
fi

# Самый свежий ncu из /opt/nvidia/nsight-compute/*/ncu (2025.4.1+ умеет
# sm_120); старый из PATH (CUDA 12.4) — только как последний вариант.
NCU="$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1)"
[[ -n "$NCU" ]] || NCU="$(command -v ncu || true)"
if [[ -z "$NCU" ]]; then
  echo "ncu не найден. Нужен Nsight Compute 12.8+ (sm_120):" >&2
  echo "  sudo apt install nsight-compute" >&2
  exit 1
fi
echo "ncu: $NCU"
"$NCU" --version | head -2
ulimit -l unlimited 2>/dev/null || true   # CUPTI требует unlimited memlock

if [[ ! -x build/submission ]]; then
  echo "нет build/submission — сначала соберите:" >&2
  echo "  cmake --build build --target submission" >&2
  exit 1
fi
if [[ ! -f "$IMG" ]]; then
  echo "вход не найден: $IMG" >&2
  exit 1
fi

FAILED=()
# profile <export_name> <mode> [tile_w tile_h]
# Не роняет весь прогон при ошибке одного конфига: соберёт список в FAILED.
profile() {
  local name=$1 mode=$2 img=$3 tw=${4:-} th=${5:-}
  local args=(--input "$img" --output "$OUT/out_$name.png"
              --mode "$mode" --repeat 1 --warmup 1)
  if [[ -n "$tw" ]]; then args+=(--tile-w "$tw" --tile-h "$th"); fi
  echo
  echo "=== $name (mode=$mode tile=${tw:-дефолт}x${th:-дефолт}) ==="

  # Чистим старые отчёты (legacy .ncu-rep и сжатый .ncu-repz), чтобы импорт
  # не схватил устаревший файл.
  rm -f "$OUT/$name.ncu-rep" "$OUT/$name.ncu-repz"

  if ! "$NCU" --set full \
       --kernel-name "regex:Sobel" \
       --launch-skip 1 --launch-count 1 \
       --export "$OUT/$name" --force-overwrite \
       ./build/submission "${args[@]}"; then
    echo "!! $name: ncu-профилирование не удалось" >&2
    FAILED+=("$name")
    return 0
  fi

  # ncu 2026.x пишет .ncu-repz; на всякий случай берём реально созданный файл.
  local rep=""
  local cand
  for cand in "$OUT/$name.ncu-repz" "$OUT/$name.ncu-rep"; do
    if [[ -f "$cand" ]]; then rep="$cand"; break; fi
  done
  if [[ -z "$rep" ]]; then
    echo "!! $name: отчёт не создан экспортом" >&2
    FAILED+=("$name")
    return 0
  fi

  if ! "$NCU" --import "$rep" --csv --page raw >"$OUT/$name.csv" 2>"$OUT/$name.csv.err"; then
    echo "!! $name: экспорт CSV не удался: $(tr '\n' ' ' <"$OUT/$name.csv.err")" >&2
    rm -f "$OUT/$name.csv.err"
    FAILED+=("$name")
    return 0
  fi
  rm -f "$OUT/$name.csv.err"
  echo "-> $rep + $OUT/$name.csv"
  return 0
}

# 8 канонических режимов (дефолтные тайлы: global/shared 32x8, shared2 64x16,
# global2 64x32, global3/shared3 32x64, global4/shared4 закрывают 128x64).
MODES=(global shared global2 shared2 global3 shared3 global4 shared4)

# run_sizes <вход.png> <суффикс имён>: все 8 режимов на одном входе.
run_sizes() {
  local img=$1 suffix=$2 mode
  for mode in "${MODES[@]}"; do
    profile "${mode}${suffix}" "$mode" "$img"
  done
}

if ((BIG)); then
  for n in 4096 8192 12288; do
    if ((n == 4096)); then
      img=data/photo_4096x4096.png
    else
      img="data/synth_${n}x${n}.png"
    fi
    if [[ ! -f "$img" ]]; then
      echo "нет входа: $img (синтетику генерирует tools/prof/run_big.sh)" >&2
      exit 1
    fi
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    need_mib=$((n * n * 2 / 1048576 + 500))
    if [[ -n "$free_mib" ]] && ((free_mib < need_mib)); then
      echo "мало VRAM для ${n}²: free ${free_mib} MiB < ~${need_mib} MiB — пропуск" >&2
      continue
    fi
    suffix=""
    ((n != 4096)) && suffix="_${n}"
    run_sizes "$img" "$suffix"
  done
else
  run_sizes "$IMG" ""
fi

# Развёртка по тайлам (конфиги как в tests/bench.py): как размер тайла
# влияет на DRAM/L2-чтения и ста́ллы. shared2 64x16 — дефолт, уже выше.
if ((SWEEP)); then
  for cfg in "shared 16 16" "shared 32 16" "shared 32 32" "shared 64 16" \
             "shared 128 8" "shared2 32 32" "shared2 64 32" "shared2 128 16"; do
    read -r mode tw th <<<"$cfg"
    profile "${mode}_${tw}x${th}" "$mode" "$IMG" "$tw" "$th"
  done
fi

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "готово с ошибками: ${FAILED[*]}" >&2
  exit 1
fi
echo "все конфиги готовы: results/ncu/<name>.ncu-repz (GUI), results/ncu/<name>.csv (метрики)"
echo "таблицы/графики для README:  python3 tools/prof/render_ncu.py"
