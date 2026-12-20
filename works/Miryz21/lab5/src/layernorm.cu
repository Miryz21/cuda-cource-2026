// Lab 5: ядра LayerNorm по строкам признаков с backward.

#include <cuda_runtime.h>

#include <cstddef>

#include "common.cuh"
#include "layernorm.cuh"

namespace {

// Forward одной строки: блок на строку; две редукции (среднее, дисперсия),
// затем запись нормализованных значений.
__global__ void LayerNormForwardKernel(const float *x, const float *gamma,
                                       const float *beta, std::size_t n,
                                       float eps, float *y, float *row_mean,
                                       float *row_rstd) {
  __shared__ float red[32];
  const std::size_t row = blockIdx.x;
  const float *xr = x + row * n;
  float *yr = y + row * n;
  float partial = 0.0f;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    partial += xr[j];
  }
  const float mean = BlockReduceSum(partial, red) / n;
  if (threadIdx.x == 0) {
    row_mean[row] = mean;
  }
  partial = 0.0f;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    const float delta = xr[j] - mean;
    partial += delta * delta;
  }
  const float rstd = rsqrtf(BlockReduceSum(partial, red) / n + eps);
  if (threadIdx.x == 0) {
    row_rstd[row] = rstd;
  }
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    yr[j] = gamma[j] * (xr[j] - mean) * rstd + beta[j];
  }
}

// Backward по входу: производная xhat по x содержит вклад через mu и var,
// поэтому средние берутся с весом gamma:
// dx[j] = rstd*(gamma[j]*dy[j] - mean(gamma*dy) - xhat[j]*mean(gamma*dy*xhat)).
__global__ void LayerNormBackwardInputKernel(const float *x, const float *dy,
                                             const float *gamma,
                                             const float *row_mean,
                                             const float *row_rstd,
                                             std::size_t n, float *dx) {
  __shared__ float red[32];
  const std::size_t row = blockIdx.x;
  const float *xr = x + row * n;
  const float *dyr = dy + row * n;
  float *dxr = dx + row * n;
  const float mean = row_mean[row];
  const float rstd = row_rstd[row];
  float sum_gdy = 0.0f;
  float sum_gdy_xhat = 0.0f;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    const float weighted = gamma[j] * dyr[j];
    const float xhat = (xr[j] - mean) * rstd;
    sum_gdy += weighted;
    sum_gdy_xhat += weighted * xhat;
  }
  const float mean_gdy = BlockReduceSum(sum_gdy, red) / n;
  const float mean_gdy_xhat = BlockReduceSum(sum_gdy_xhat, red) / n;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    const float xhat = (xr[j] - mean) * rstd;
    dxr[j] = rstd * (gamma[j] * dyr[j] - mean_gdy - xhat * mean_gdy_xhat);
  }
}

// Backward по параметрам: поток на признак, сумма по строкам батча —
// детерминированная редукция без атомиков.
__global__ void LayerNormBackwardParamsKernel(const float *x, const float *dy,
                                              const float *row_mean,
                                              const float *row_rstd,
                                              std::size_t batch, std::size_t n,
                                              float *dgamma, float *dbeta) {
  const std::size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) {
    return;
  }
  float gamma_grad = 0.0f;
  float beta_grad = 0.0f;
  for (std::size_t row = 0; row < batch; ++row) {
    const float xhat = (x[row * n + j] - row_mean[row]) * row_rstd[row];
    const float grad = dy[row * n + j];
    gamma_grad += grad * xhat;
    beta_grad += grad;
  }
  dgamma[j] = gamma_grad;
  dbeta[j] = beta_grad;
}

constexpr int block_threads = 256;  // потоков в блоке редукций и параметров

}  // namespace

int LayerNormForward(const float *x, const float *gamma, const float *beta,
                     std::size_t batch, std::size_t n, float eps, float *y,
                     float *row_mean, float *row_rstd) {
  if (batch == 0 || n == 0) {
    return 1;
  }
  LayerNormForwardKernel<<<batch, block_threads>>>(x, gamma, beta, n, eps, y,
                                                   row_mean, row_rstd);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int LayerNormBackward(const float *x, const float *dy, const float *gamma,
                      const float *row_mean, const float *row_rstd,
                      std::size_t batch, std::size_t n, float *dx,
                      float *dgamma, float *dbeta) {
  if (batch == 0 || n == 0) {
    return 1;
  }
  LayerNormBackwardInputKernel<<<batch, block_threads>>>(x, dy, gamma, row_mean,
                                                         row_rstd, n, dx);
  CUDA_CHECK(cudaGetLastError());
  const std::size_t param_blocks = (n + block_threads - 1) / block_threads;
  LayerNormBackwardParamsKernel<<<param_blocks, block_threads>>>(
      x, dy, row_mean, row_rstd, batch, n, dgamma, dbeta);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}