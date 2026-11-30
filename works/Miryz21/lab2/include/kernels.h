// Публичный интерфейс ядер Lab 2: запуск наивного и tiled GEMM, демон bank
// conflicts. Ядра определены в src/kernels.cu и наружу не видны — вызывающий
// код использует только эти хост-обёртки.

#ifndef LAB2_KERNELS_H_
#define LAB2_KERNELS_H_

#include <cuda_runtime.h>

struct GemmDims {
  int m;
  int k;
  int n;
};

// Запускает C = A*B (row-major, FP32): mode = "naive" | "tiled".
// Для tiled tile — сторона тайла (16 или 32). Возвращает false при ошибке
// запуска.
bool LaunchGemm(const char* mode, int tile, GemmDims dims, const float* d_a,
                const float* d_b, float* d_c, cudaStream_t stream);

// Эксперимент по bank conflicts: 32 потока на warp читают столбец
// shared-массива [rows][32] (конфликт 32-кратный) или [rows][33] (padding,
// конфликтов нет). mode = "conflict" | "padded". Результат каждого потока —
// сумма столбца.
bool LaunchBankDemo(int mode_padded, int rows, int reps, float* d_out,
                    cudaStream_t stream);

#endif  // LAB2_KERNELS_H_
