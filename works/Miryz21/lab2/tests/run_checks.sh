#!/usr/bin/env bash
# Проверки и измерения Lab 2: самопроверка задания, неполные тайлы, точные случаи,
# сравнение naive / tiled(16) / tiled(32) с cuBLAS.
# Запуск из каталога лабораторной: bash tests/run_checks.sh
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data results

# 1. Пример самопроверки из задания: 2x3 на 3x2, ожидаем 58 64 / 139 154.
cat > data/example.txt <<'EOF'
2 3 2
1 2 3
4 5 6
7 8
9 10
11 12
EOF
printf '2 2\n58 64\n139 154\n' > data/example.expected.txt
for mode in naive tiled; do
    ./build/submission --input data/example.txt --output "results/example.${mode}.out" \
        --mode "$mode" >/dev/null
    cmp results/example."${mode}".out data/example.expected.txt
    echo "example ${mode}: точное совпадение с ожидаемым"
done

# 2. Прямоугольный случай с неполными тайлами (127x65 на 65x257), оба тайла.
python3 tests/gen_data.py --m 127 --k 65 --n 257 --seed 11 --out data/rect_127_65_257.txt
for mode in naive tiled; do
    for tile in 16 32; do
        out="results/rect.${mode}.${tile}.out"
        ./build/submission --input data/rect_127_65_257.txt --output "$out" \
            --mode "$mode" --tile "$tile" >/dev/null
        python3 tests/verify.py --input data/rect_127_65_257.txt --output "$out"
    done
done

# 3. Точные целые входы: произведения и суммы представимы в FP32, ожидаем точного совпадения.
python3 tests/gen_data.py --m 64 --k 64 --n 64 --seed 5 --kind exact --out data/exact_64.txt
python3 tests/gen_data.py --m 33 --k 17 --n 65 --seed 6 --kind exact --out data/exact_33_17_65.txt
for f in data/exact_64.txt data/exact_33_17_65.txt; do
    base="$(basename "$f" .txt)"
    for mode in naive tiled; do
        out="results/${base}.${mode}.out"
        ./build/submission --input "$f" --output "$out" --mode "$mode" >/dev/null
        python3 tests/verify.py --input "$f" --output "$out"
    done
done

# 4. Нулевые размерности: заголовок есть, значений C нет, код возврата 0.
# M=0: A — 0 чисел, B (K×N) читается полностью.
printf '0 2 2\n1 2\n3 4\n' > data/zero_m.txt
printf '3 0 2\n' > data/zero_k.txt
printf '2 3 0\n1 2 3\n4 5 6\n' > data/zero_n.txt
for f in data/zero_m.txt data/zero_k.txt data/zero_n.txt; do
    base="$(basename "$f" .txt)"
    ./build/submission --input "$f" --output "results/${base}.out" --mode tiled
    expected="$(awk 'NR==1{print $1" "$3}' "$f")"
    test "$(head -1 "results/${base}.out")" = "$expected"
    if [ "$base" = "zero_k" ]; then
        # K=0: C по формуле равна нулям, строки M×N присутствуют.
        test "$(tail -n +2 "results/${base}.out" | tr -d ' \n')" = "000000"
        echo "${base}: заголовок и нули C корректны"
    else
        test "$(wc -l < "results/${base}.out")" -eq 1
        echo "${base}: заголовок корректен, значений нет"
    fi
done

# 5. Измерения на квадратных размерах: naive, tiled 16, tiled 32.
# Sizes задаются переменной окружения SIZES (по умолчанию — лёгкий набор).
SIZES="${SIZES:-256 512 1024}"
for size in $SIZES; do
    python3 tests/gen_data.py --m "$size" --k "$size" --n "$size" --seed 3 --out \
        "data/sq_${size}.txt"
done
for size in $SIZES; do
    for mode in naive tiled; do
        for tile in 16 32; do
            ./build/submission --input "data/sq_${size}.txt" \
                --output "results/perf_sq_${size}.${mode}.${tile}.out" \
                --mode "$mode" --tile "$tile" --repeat 20 \
                | tee "results/perf_sq_${size}.${mode}.${tile}.log" >/dev/null
            python3 tests/verify.py --input "data/sq_${size}.txt" \
                --output "results/perf_sq_${size}.${mode}.${tile}.out" \
                >> "results/perf_sq_${size}.${mode}.${tile}.log"
        done
    done
done

# 6. Эксперимент по bank conflicts.
./build/submission --input data/example.txt --output results/bank.out --mode bank \
    --repeat 20 | tee results/bank.log
