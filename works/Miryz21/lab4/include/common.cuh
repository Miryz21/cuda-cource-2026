// Lab 4: CUDA-утилиты общего назначения — проверка ошибок и RAII-буферы.

#ifndef LAB4_COMMON_CUH_
#define LAB4_COMMON_CUH_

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

// Device-буфер float'ов: cudaMalloc в конструкторе, cudaFree в деструкторе.
// Копирование запрещено (защита от double-free), перемещение разрешено
// (передача владения). Нулевой размер допустим: Get() == nullptr.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) {
    if (n > 0) {
      CUDA_CHECK_VOID(cudaMalloc(&ptr_, n * sizeof(float)));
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

  float *Get() const { return ptr_; }

 private:
  void Release() {
    if (ptr_ != nullptr) {
      CUDA_CHECK_VOID(cudaFree(ptr_));
      ptr_ = nullptr;
    }
  }

  float *ptr_ = nullptr;
};

#endif  // LAB4_COMMON_CUH_
