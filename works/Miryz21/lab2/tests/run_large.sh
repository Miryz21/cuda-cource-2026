#!/usr/bin/env bash
# Замеры Lab 2 на крупных размерах: naive / tiled 16 / tiled 32 + cuBLAS,
# медианы по 30 прогонов, каждый прогон сверяется с FP64-эталоном.
# Логи: results/large_<size>.<mode>.<tile>.log
# Запуск из каталога лабораторной (предварительно освободить VRAM):
#   bash tests/run_large.sh                       # размеры 2048 3072
#   SIZES="4096" bash tests/run_large.sh          # размер по выбору (файлы ~0.4 ГБ)
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data results
export CUBLAS_WORKSPACE_CONFIG=:4096:8

SIZES="${SIZES:-2048 3072}"
REPEAT="${REPEAT:-30}"

# 1. Генерация входов
for size in $SIZES; do
    f="data/sq_${size}.txt"
    if [ ! -f "$f" ]; then
        echo "[gen] m=k=n=$size -> $f"
        python3 tests/gen_data.py --m "$size" --k "$size" --n "$size" --seed 3 --out "$f"
    fi
done

# 2. Прогоны: naive (tile не влияет), tiled 16, tiled 32; cuBLAS в тех же логах
for size in $SIZES; do
    for cfg in "naive 16" "tiled 16" "tiled 32"; do
        set -- $cfg
        mode="$1"; tile="$2"
        log="results/large_${size}.${mode}.${tile}.log"
        out="results/large_${size}.${mode}.${tile}.out"
        echo "[run] size=$size mode=$mode tile=$tile repeat=$REPEAT -> $log"
        ./build/submission --input "data/sq_${size}.txt" --output "$out" \
            --mode "$mode" --tile "$tile" --repeat "$REPEAT" | tee "$log" >/dev/null
        python3 tests/verify.py --input "data/sq_${size}.txt" --output "$out" >> "$log"
    done
done

echo "[done] логи в results/large_*.log"
grep -H "GFLOP\|verify" results/large_*.log
