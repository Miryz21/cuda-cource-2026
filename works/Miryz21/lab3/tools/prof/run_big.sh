#!/usr/bin/env bash
# Бенчмарк всех режимов на синтетике 16384×16384 (256 МБ вход + 256 МБ выход
# на GPU). Нужна свободная VRAM ≳ 700 МБ (проверить: nvidia-smi).
#
#   bash tools/prof/run_big.sh [сторона]     # по умолчанию 16384
#
# Синтетика генерируется venv-ом при отсутствии; результаты — в results/big/.
set -euo pipefail
cd "$(dirname "$0")/../.."

N="${1:-16384}"
IMG="data/synth_${N}x${N}.png"
OUT=results/big
mkdir -p "$OUT"

FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)"
NEED_MIB=$(( N * N * 2 / 1048576 + 150 ))
echo "свободно VRAM: ${FREE_MIB} MiB, нужно ~${NEED_MIB} MiB"
if (( FREE_MIB < NEED_MIB )); then
  echo "мало VRAM — освободи видеокарту (см. nvidia-smi --query-compute-apps=pid,used_memory --format=csv)"
  exit 1
fi

if [[ ! -f "$IMG" ]]; then
  echo "генерирую $IMG (~$(( N * N / 1048576 )) МБ, ПСВ-кодирование ~2 сек на млн пикселей)..."
  .venv/bin/python - "$IMG" "$N" <<'EOF'
import sys
import numpy as np
from PIL import Image
path, n = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(1234)
a = rng.integers(0, 256, size=(n, n), dtype=np.uint8)
Image.fromarray(a, mode="L").save(path, compress_level=1)
EOF
fi

[[ -x build/submission ]] || { echo "нет build/submission — собери сначала"; exit 1; }

for mode in global global2 global3 global4 shared shared2 shared3 shared4; do
  echo "=== $mode ==="
  ./build/submission --input "$IMG" --output "$OUT/out_${mode}.png" \
      --mode "$mode" --repeat 5 --warmup 1 \
      2>&1 | tee "$OUT/${mode}.txt"
done

echo "готово: $OUT/"
