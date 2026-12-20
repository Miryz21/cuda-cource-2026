// Lab 5: CUDA-утилиты общего назначения — проверка ошибок и RAII-буферы.

#ifndef LAB5_COMMON_CUH_
#define LAB5_COMMON_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>

// Проверка CUDA-вызова с ранним выходом из функции заданным значением
// (по умолчанию 1 — ошибка выполнения). Один if без do-while: каждое место
// проверки стоит анализатору один оператор.
#define CUDA_CHECK(call) CUDA_CHECK_R((call), 1)
#define CUDA_CHECK_R(call, retval)                                                \
  if (const cudaError_t err_ = (call); err_ != cudaSuccess) {                     \
    std::cerr << "CUDA ошибка: " << cudaGetErrorString(err_) << " (строка " \
              << __LINE__ << ")\n";                                               \
    return retval;                                                                \
  }
#define CUDA_CHECK_VOID(call)                                                     \
  if (const cudaError_t err_ = (call); err_ != cudaSuccess) {                     \
    std::cerr << "CUDA ошибка: " << cudaGetErrorString(err_) << " (строка " \
              << __LINE__ << ")\n";                                               \
    return;                                                                       \
  }

// Сумма и максимум по всему блоку: shuffle внутри варпа, затем по варпам.
// shared — массив не менее 32 float'ов на блок (выделяет вызывающее ядро);
// в начале функции есть синхронизация, поэтому повторные вызовы безопасны.
__device__ inline float BlockReduceSum(float value, float *shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  __syncthreads();
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int num_warps = (blockDim.x + 31) >> 5;
  value = threadIdx.x < num_warps ? shared[threadIdx.x] : 0.0f;
  __syncthreads();
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
      shared[0] = value;
    }
  }
  __syncthreads();
  return shared[0];
}

__device__ inline float BlockReduceMax(float value, float *shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  __syncthreads();
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int num_warps = (blockDim.x + 31) >> 5;
  value = threadIdx.x < num_warps ? shared[threadIdx.x] : -INFINITY;
  __syncthreads();
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    if (lane == 0) {
      shared[0] = value;
    }
  }
  __syncthreads();
  return shared[0];
}

// Device-буфер элементов типа T: cudaMalloc в конструкторе, cudaFree в
// деструкторе. Копирование запрещено (защита от double-free), перемещение
// разрешено (передача владения). Нулевой размер допустим: Get() == nullptr.
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) {
    if (n > 0) {
      CUDA_CHECK_VOID(cudaMalloc(&ptr_, n * sizeof(T)));
    }
  }
  ~DeviceBuffer() { Release(); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  DeviceBuffer(DeviceBuffer &&other) noexcept : ptr_(other.ptr_) {
    other.ptr_ = nullptr;
  }
  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
      Release();
      ptr_ = other.ptr_;
      other.ptr_ = nullptr;
    }
    return *this;
  }

  T *Get() const { return ptr_; }

 private:
  void Release() {
    if (ptr_ != nullptr) {
      CUDA_CHECK_VOID(cudaFree(ptr_));
      ptr_ = nullptr;
    }
  }

  T *ptr_ = nullptr;
};

#endif  // LAB5_COMMON_CUH_