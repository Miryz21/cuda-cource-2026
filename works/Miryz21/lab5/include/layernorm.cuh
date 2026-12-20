// Lab 5: LayerNorm по строкам признаков (gamma/beta) с backward.

#ifndef LAB5_LAYERNORM_CUH_
#define LAB5_LAYERNORM_CUH_

#include <cstddef>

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

#endif  // LAB5_LAYERNORM_CUH_