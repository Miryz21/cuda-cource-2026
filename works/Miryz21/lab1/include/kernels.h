// Публичный интерфейс ядер Lab 1: сложение векторов, SAXPY и ReLU.
// Ядра определены в src/kernels.cu и наружу не видны — вызывающий код
// использует только эту хост-обёртку.

#ifndef LAB1_KERNELS_H_
#define LAB1_KERNELS_H_

#include <cuda_runtime.h>

// Запускает операцию op = "add" | "saxpy" | "relu" над n элементами в режиме
// доступа mode = "coalesced" | "noncoalesced" (grid = ceil(n / block)).
// add: out = a + b; saxpy: out = alpha * a + b; relu: out = max(a, 0),
// d_b не используется. Все указатели — DEVICE-память. Возвращает false при
// неизвестной операции или ошибке запуска.
bool LaunchOp(const char* op, const char* mode, int block, int n, float alpha,
              const float* d_a, const float* d_b, float* d_out,
              cudaStream_t stream);

#endif  // LAB1_KERNELS_H_
