#!/usr/bin/env bash
# Проверки и измерения Lab 1: размеры вокруг границы блока, оба режима.
# Запуск из каталога лабораторной: bash tests/run_checks.sh
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data results

# Пример из задания: точная сверка выхода (оба режима).
cat > data/spec_example.txt <<'EOF'
3 0.5
-3 2
1 -5
4 0.5
EOF
cat > data/spec_example.expected <<'EOF'
-1 0.5 0
-4 -4.5 1
4.5 2.5 4
EOF
for mode in coalesced noncoalesced; do
    ./build/submission --input data/spec_example.txt \
        --output "results/spec_example.${mode}.out" --mode "$mode"
    diff -u data/spec_example.expected "results/spec_example.${mode}.out"
    echo "spec_example ${mode}: точное совпадение с примером из задания"
done

# Пустой вход: пустой выходной файл, код 0, ядра не запускаются.
python3 tests/gen_data.py --n 0 --seed 42 --alpha 2.0 --kind zeros --out data/empty.txt
./build/submission --input data/empty.txt --output results/empty.out
test ! -s results/empty.out
echo "n=0: пустой выход, код 0"

SIZES=(1 2 15 255 256 257 1000 1048576 10485760)
for n in "${SIZES[@]}"; do
    python3 tests/gen_data.py --n "$n" --seed 42 --alpha 2.0 --kind mixed-sign \
        --out "data/rand_${n}.txt"
done
python3 tests/gen_data.py --n 256 --seed 7 --alpha 2.0 --kind zeros --out data/zeros_256.txt
python3 tests/gen_data.py --n 1000 --seed 11 --alpha 0.5 --kind mixed-sign \
    --out data/alpha_half_1000.txt

for f in data/rand_255.txt data/rand_256.txt data/rand_257.txt data/zeros_256.txt \
    data/alpha_half_1000.txt; do
    base="$(basename "$f" .txt)"
    for mode in coalesced noncoalesced; do
        ./build/submission --input "$f" --output "results/${base}.${mode}.out" \
            --mode "$mode"
        python3 tests/verify.py --input "$f" \
            --output "results/${base}.${mode}.out"
    done
done

# Измерения на больших массивах: оба режима, несколько размеров блока.
for n in 1048576 10485760; do
    for block in 128 256 512; do
        for mode in coalesced noncoalesced; do
            ./build/submission --input "data/rand_${n}.txt" \
                --output "results/perf_${n}.${block}.${mode}.out" \
                --mode "$mode" --block "$block" --repeat 20
        done
    done
done
