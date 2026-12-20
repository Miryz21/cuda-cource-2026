#!/usr/bin/env bash
# Сборка и запуск численных тестов lab5: test_ops (LayerNorm и softmax/CE
# против конечных разностей) и test_compact (exclusive scan/scatter против
# thrust). cuDNN этим тестам не нужен; компиляция как в run_tests.sh lab4.
set -euo pipefail
cd "$(dirname "$0")/.."

NVCC="${NVCC:-nvcc}"
FLAGS=(-O3 -DNDEBUG -std=c++17 -arch=native -Iinclude)
# CUDA 13: thrust (CCCL) лежит в include/cccl; в старых версиях — в корне include.
CUDA_HOME="$(dirname "$(dirname "$(command -v "$NVCC")")")"
if [[ -d "$CUDA_HOME/include/cccl" ]]; then
  FLAGS+=("-I$CUDA_HOME/include/cccl")
fi

mkdir -p build
"$NVCC" "${FLAGS[@]}" tests/test_ops.cu src/layernorm.cu src/softmax_ce.cu -o build/test_ops
"$NVCC" "${FLAGS[@]}" tests/test_compact.cu src/compact.cu -o build/test_compact
./build/test_compact
./build/test_ops