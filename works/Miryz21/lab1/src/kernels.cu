// CUDA-ядра Lab 1: сложение векторов, SAXPY и ReLU.
//
// Каждый поток обрабатывает ровно один элемент массива (паттерн Map).
// Для каждой операции есть два варианта обращения к памяти:
// - coalesced:   соседние потоки одного warp читают и пишут соседние элементы;
// - noncoalesced: та же логическая операция, но соседние потоки обращаются
//   к элементам с шагом gridDim.x (транспонированная схема индексации).
// Оба варианта дают идентичный результат и обрабатывают одинаковое число
// элементов, различается только организация обращений к global memory.
//
// Наружу из этого файла видна только хост-обёртка LaunchOp (src/kernels.cu ->
// include/kernels.h): она выбирает ядро по op и mode и запускает его.

#include <cuda_runtime.h>

#include <cstring>

#include "kernels.h"

// Коалесцированный вариант: i = blockIdx.x * blockDim.x + threadIdx.x.
__global__ void AddCoalesced(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = a[i] + b[i];
  }
}

// Некоалесцированный вариант: поток (b, t) обрабатывает элемент t * grid + b,
// поэтому потоки одного warp (соседние t) обращаются к элементам на расстоянии
// gridDim.x друг от друга. Схема биективна: все индексы 0..n-1 покрываются
// ровно по одному разу (лишние индексы отбрасываются проверкой j < n).
__global__ void AddNonCoalesced(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ out, int n) {
  int j = threadIdx.x * gridDim.x + blockIdx.x;
  if (j < n) {
    out[j] = a[j] + b[j];
  }
}

// SAXPY: out[i] = alpha * x[i] + y[i].
// Отдельный выходной буфер вместо in-place: многократные прогоны должны
// каждый раз получать одинаковые входы x и y.
__global__ void SaxpyCoalesced(const float* __restrict__ x,
                               const float* __restrict__ y,
                               float* __restrict__ out, float alpha, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = alpha * x[i] + y[i];
  }
}

__global__ void SaxpyNonCoalesced(const float* __restrict__ x,
                                  const float* __restrict__ y,
                                  float* __restrict__ out, float alpha, int n) {
  int j = threadIdx.x * gridDim.x + blockIdx.x;
  if (j < n) {
    out[j] = alpha * x[j] + y[j];
  }
}

// ReLU: out[i] = max(0, x[i]).
__global__ void ReluCoalesced(const float* __restrict__ x,
                              float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = fmaxf(x[i], 0.0f);
  }
}

__global__ void ReluNonCoalesced(const float* __restrict__ x,
                                 float* __restrict__ out, int n) {
  int j = threadIdx.x * gridDim.x + blockIdx.x;
  if (j < n) {
    out[j] = fmaxf(x[j], 0.0f);
  }
}

bool LaunchOp(const char* op, const char* mode, int block, int n, float alpha,
              const float* d_a, const float* d_b, float* d_out,
              cudaStream_t stream) {
  const int grid = (n + block - 1) / block;
  const bool coal = (std::strcmp(mode, "coalesced") == 0);
  if (std::strcmp(op, "add") == 0) {
    if (coal) {
      AddCoalesced<<<grid, block, 0, stream>>>(d_a, d_b, d_out, n);
    } else {
      AddNonCoalesced<<<grid, block, 0, stream>>>(d_a, d_b, d_out, n);
    }
  } else if (std::strcmp(op, "saxpy") == 0) {
    if (coal) {
      SaxpyCoalesced<<<grid, block, 0, stream>>>(d_a, d_b, d_out, alpha, n);
    } else {
      SaxpyNonCoalesced<<<grid, block, 0, stream>>>(d_a, d_b, d_out, alpha, n);
    }
  } else if (std::strcmp(op, "relu") == 0) {
    if (coal) {
      ReluCoalesced<<<grid, block, 0, stream>>>(d_a, d_out, n);
    } else {
      ReluNonCoalesced<<<grid, block, 0, stream>>>(d_a, d_out, n);
    }
  } else {
    return false;
  }
  return cudaGetLastError() == cudaSuccess;
}
