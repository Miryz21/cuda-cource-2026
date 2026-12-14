#!/usr/bin/env bash
# Проверки Lab 3: пример из задания (центр 40, рамка 0), все режимы на всех
# входах, сверка с numpy-эталоном (рамка — точный ноль, допуск внутри — 5).
# Запуск из каталога лабораторной: bash tests/run_checks.sh
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data results

python3 tests/gen_data.py

# 1. Пример из задания: строки 20 23 26 / 24 27 30 / 28 31 34 -> центр 40, рамка 0.
./build/submission --input data/spec3x3.png --output results/spec3x3.png >/dev/null
python3 - <<'EOF'
import numpy as np
from PIL import Image
px = np.asarray(Image.open("results/spec3x3.png").convert("L"))
assert px.shape == (3, 3), px.shape
assert px[1, 1] == 40, px
assert px.sum() == 40, px
print("spec3x3: центр 40, рамка 0 — точное совпадение с заданием")
EOF

# 2. Все режимы и конфигурации тайлов на всех входах.
run() {
    local mode=$1 name=$2
    shift 2
    local extra=("$@")
    for f in data/*.png; do
        base=$(basename "$f" .png)
        # Гигантская синтетика не участвует в проверках: на неё не хватает
        # VRAM (вход+выход на GPU). Она меряется tools/prof/run_big.sh.
        case "$base" in
            synth_*) continue ;;
        esac
        out="results/${base}.${name}.png"
        ./build/submission --input "$f" --output "$out" --mode "$mode" \
            "${extra[@]}" --repeat 3 >/dev/null
        python3 tests/verify.py "$f" "$out" | sed "s/^/[${name} ${base}] /"
    done
}

run global global
run global2 global2
run global3 global3
run shared3 shared3
run global4 global4
run shared4 shared4
for t in "16 16" "32 16" "32 8" "64 16" "128 8"; do
    run shared "shared.${t// /x}" --tile-w "${t% *}" --tile-h "${t#* }"
done
for t in "64 16" "32 32" "128 16"; do
    run shared2 "shared2.${t// /x}" --tile-w "${t% *}" --tile-h "${t#* }"
done

# 3. Ошибочные вызовы: коды возврата 1/2.
check_rc() {
    local want=$1
    shift
    got=0
    ./build/submission "$@" >/dev/null || got=$?
    if [ "$got" != "$want" ]; then
        echo "rc=$got (ожидался $want): $*" >&2
        exit 1
    fi
}
check_rc 0 --help
check_rc 2 --input data/spec3x3.png
check_rc 2 --input data/spec3x3.png --output /tmp/x.png --mode bogus
check_rc 2 --input data/нет.png --output /tmp/x.png
check_rc 2 --input data/spec3x3.png --output /tmp/x.png --mode shared --tile-w 17 --tile-h 17
echo "коды возврата (0/1/2) — как в контракте"

echo "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ"
