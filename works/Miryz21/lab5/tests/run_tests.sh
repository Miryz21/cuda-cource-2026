#!/usr/bin/env bash
# Сборка и запуск численных тестов lab5: test_ops (LayerNorm и softmax/CE
# против конечных разностей), test_compact (exclusive scan/scatter против
# thrust), test_prepare (выборка, нормализация, crop+flip против CPU-эталона)
# и test_net (forward/backward сети, DUMP для torch-сверки). Дополнительно
# собирается build/profile_step — стенд профиля шага для отчёта (запуск
# вручную: требует датасет).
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
"$NVCC" "${FLAGS[@]}" tests/test_ops.cu src/layernorm.cu src/softmax_ce.cu -o build/test_ops
"$NVCC" "${FLAGS[@]}" tests/test_compact.cu src/compact.cu -o build/test_compact
"$NVCC" "${FLAGS[@]}" tests/test_prepare.cu src/prepare.cu -o build/test_prepare
"$NVCC" "${FLAGS[@]}" tests/test_net.cu src/net.cu src/layernorm.cu \
  src/softmax_ce.cu -o build/test_net -lcudnn -lcublas
"$NVCC" "${FLAGS[@]}" tests/profile_step.cu src/data.cu src/net.cu \
  src/layernorm.cu src/softmax_ce.cu src/prepare.cu -o build/profile_step \
  -lcudnn -lcublas
export LD_LIBRARY_PATH="${LD_PATH:+$LD_PATH:}${LD_LIBRARY_PATH:-}"
./build/test_compact
./build/test_ops
./build/test_prepare
./build/test_net > /dev/null
echo "test_net: DUMP собран"