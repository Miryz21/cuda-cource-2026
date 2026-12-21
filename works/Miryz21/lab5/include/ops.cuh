// Lab 5: собственные операции — LayerNorm по строкам признаков, устойчивые
// softmax/cross-entropy и компакция индексов ошибок (exclusive scan + scatter).

#ifndef LAB5_OPS_CUH_
#define LAB5_OPS_CUH_

#include <cstddef>

#include "common.cuh"

// --- LayerNorm по строкам признаков (gamma/beta) с backward. ---

// Forward по батчу строк: y = gamma * (x - mean) / sqrt(var + eps) + beta,
// mean/var по n признакам одной строки (дисперсия с делением на n, без
// поправки). row_mean/row_rstd сохраняются для backward.
int LayerNormForward(const float *x, const float *gamma, const float *beta,
                     std::size_t batch, std::size_t n, float eps, float *y,
                     float *row_mean, float *row_rstd);

// Backward: dx по строкам и dgamma/dbeta суммой по батчу. dy — градиент
// скалярной функции по y; row_mean/row_rstd — из forward того же прохода.
int LayerNormBackward(const float *x, const float *dy, const float *gamma,
                      const float *row_mean, const float *row_rstd,
                      std::size_t batch, std::size_t n, float *dx,
                      float *dgamma, float *dbeta);

// --- Устойчивые softmax/cross-entropy по логитам с backward. ---

// Forward: построчный логит-loss с вычитанием максимума:
// loss_i = logsumexp(logits_i) - logits_i[label_i]; без усреднения —
// усреднение по батчу делает вызывающая сторона (sum(row_loss)/batch).
int SoftmaxCrossEntropyForward(const float *logits, const int *labels,
                               std::size_t batch, std::size_t n,
                               float *row_loss);

// Backward: dlogits[i, j] = (softmax[i, j] - onehot(label_i)) / batch —
// объединённый backward softmax/cross-entropy, якобиан не материализуется.
int SoftmaxCrossEntropyBackward(const float *logits, const int *labels,
                                std::size_t batch, std::size_t n,
                                float *dlogits);

// --- Компакция: exclusive scan маски и scatter индексов. ---

// Результат компакции: плотный список исходных индексов элементов маски,
// равных 1 (в порядке входа), и его точная длина.
struct CompactResult {
  DeviceBuffer<int> indices;  // device-массив длиной count
  std::size_t count = 0;
};

// Полный конвейер на GPU: scan внутри блоков, scan сумм блоков, распространение
// смещений и scatter. mask — device-массив из нулей и единиц длины n.
// Ограничение: число блоков скана не больше 1024 (иначе код 1). Пустая маска
// (count == 0) допустима: indices пуст.
int CompactByMask(const int *mask, std::size_t n, CompactResult *result);

#endif  // LAB5_OPS_CUH_