#!/usr/bin/env bash
# Сборка и запуск численных тестов lab5: test_lab5 — четыре набора (операции
# LayerNorm и softmax/CE против конечных разностей, компакция против thrust,
# подготовка батча против CPU-эталона, DUMP-строки сети для torch-сверки).
# Дополнительно собирается build/profile_step — стенд профиля шага для отчёта
# (запуск вручную: требует датасет).
# cuDNN для test_net: переменная окружения CUDNN_ROOT — префикс с include/
# и lib/ внутри; если не задана, используются системные пути.
set -euo pipefail
cd "$(dirname "$0")/.."

NVCC="${NVCC:-nvcc}"
FLAGS=(-O3 -DNDEBUG -std=c++17 -arch=native -Iinclude)
LD_PATH=""
if [[ -n "${CUDNN_ROOT:-}" ]]; then
  FLAGS+=("-I$CUDNN_ROOT/include" "-L$CUDNN_ROOT/lib")
  LD_PATH="$CUDNN_ROOT/lib"
fi
# CUDA 13: thrust (CCCL) лежит в include/cccl; в старых версиях — в корне include.
CUDA_HOME="$(dirname "$(dirname "$(command -v "$NVCC")")")"
if [[ -d "$CUDA_HOME/include/cccl" ]]; then
  FLAGS+=("-I$CUDA_HOME/include/cccl")
fi

mkdir -p build
"$NVCC" "${FLAGS[@]}" tests/test_lab5.cu src/io.cu src/ops.cu src/net.cu \
  src/prepare.cu -o build/test_lab5 -lcudnn -lcublas
"$NVCC" "${FLAGS[@]}" tests/profile_step.cu src/io.cu src/net.cu src/ops.cu \
  src/prepare.cu -o build/profile_step -lcudnn -lcublas
export LD_LIBRARY_PATH="${LD_PATH:+$LD_PATH:}${LD_LIBRARY_PATH:-}"
./build/test_lab5 ops compact prepare
./build/test_lab5 net > /dev/null
echo "test_lab5: DUMP сети собран"