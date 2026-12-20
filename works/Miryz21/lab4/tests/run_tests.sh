#!/usr/bin/env bash
# Сборка и запуск численных тестов: test_net.cu (forward/loss/backward/SGD
# против CPU-эталона и конечных разностей) и test_reduce.cu (MseKernel
# против thrust). cuDNN указывается как в CMakeLists.txt: переменная
# окружения CUDNN_ROOT — префикс с include/ и lib/ внутри; если не задана,
# используются системные пути.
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
for t in test_net test_reduce; do
  "$NVCC" "${FLAGS[@]}" "tests/$t.cu" src/net.cu -o "build/$t" -lcudnn
done
export LD_LIBRARY_PATH="${LD_PATH:+$LD_PATH:}${LD_LIBRARY_PATH:-}"
./build/test_net
./build/test_reduce
