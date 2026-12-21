// Lab 5: ядра собственных операций — LayerNorm по строкам признаков,
// устойчивые softmax/cross-entropy и компакция (exclusive scan + scatter).

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "common.cuh"
#include "ops.cuh"

namespace {

constexpr int block_threads = 256;  // потоков в блоке редукций и строк
constexpr int scan_block = 256;  // потоков в блоке скана компакции
constexpr int max_scan_blocks = 1024;  // предел числа блоков в scan сумм

// --- LayerNorm ---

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

// --- Softmax/cross-entropy ---

// Максимум по всему блоку (та же схема, что BlockReduceSum в common.cuh):
// shuffle внутри варпа, затем по варпам; используется ядрами ниже.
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

// Forward одной строки: максимум (для устойчивости), сумма экспонент,
// loss = log(sum(exp(l - max))) - (l[label] - max).
__global__ void SoftmaxCeForwardKernel(const float *logits, const int *labels,
                                       std::size_t n, float *row_loss) {
  __shared__ float red[32];
  const std::size_t row = blockIdx.x;
  const float *lr = logits + row * n;
  float partial_max = -INFINITY;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    partial_max = fmaxf(partial_max, lr[j]);
  }
  const float max_value = BlockReduceMax(partial_max, red);
  float partial_sum = 0.0f;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    partial_sum += expf(lr[j] - max_value);
  }
  const float sum = BlockReduceSum(partial_sum, red);
  if (threadIdx.x == 0) {
    const float label_value = lr[labels[row]];
    row_loss[row] = logf(sum) - (label_value - max_value);
  }
}

// Backward одной строки: максимум и сумма экспонент пересчитываются (дешевле,
// чем хранить вероятности), затем dlogits = (exp(l - max)/sum - onehot)/batch.
__global__ void SoftmaxCeBackwardKernel(const float *logits, const int *labels,
                                        std::size_t batch, std::size_t n,
                                        float *dlogits) {
  __shared__ float red[32];
  const std::size_t row = blockIdx.x;
  const float *lr = logits + row * n;
  float *dlr = dlogits + row * n;
  float partial_max = -INFINITY;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    partial_max = fmaxf(partial_max, lr[j]);
  }
  const float max_value = BlockReduceMax(partial_max, red);
  float partial_sum = 0.0f;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    partial_sum += expf(lr[j] - max_value);
  }
  const float sum = BlockReduceSum(partial_sum, red);
  const int label = labels[row];
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    const float onehot = (j == static_cast<std::size_t>(label)) ? 1.0f : 0.0f;
    dlr[j] = (expf(lr[j] - max_value) / sum - onehot) / batch;
  }
}

// --- Компакция: exclusive scan и scatter ---

// Инклюзивный scan blockDim значений в shared-памяти (Hillis-Steele).
__device__ int InclusiveScanShared(int value, int *shared) {
  shared[threadIdx.x] = value;
  __syncthreads();
  for (int step = 1; step < static_cast<int>(blockDim.x); step <<= 1) {
    const int add = threadIdx.x >= step ? shared[threadIdx.x - step] : 0;
    __syncthreads();
    shared[threadIdx.x] += add;
    __syncthreads();
  }
  return shared[threadIdx.x];
}

// Фаза 1: exclusive scan маски внутри тайла блока и сумма тайла.
__global__ void ScanMaskKernel(const int *mask, std::size_t n, int *tile_ex,
                               int *block_sums) {
  extern __shared__ int shared[];
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * scan_block + threadIdx.x;
  const int value = i < n ? mask[i] : 0;
  const int inclusive = InclusiveScanShared(value, shared);
  if (i < n) {
    tile_ex[i] = inclusive - value;
  }
  if (threadIdx.x == scan_block - 1) {
    block_sums[blockIdx.x] = inclusive;
  }
}

// Фаза 2: exclusive scan сумм блоков одним блоком; итог — на последней
// нумерации.
__global__ void ScanBlocksKernel(const int *block_sums, int n_blocks,
                                 int *block_ex, int *total) {
  extern __shared__ int shared[];
  const int value = threadIdx.x < n_blocks ? block_sums[threadIdx.x] : 0;
  const int inclusive = InclusiveScanShared(value, shared);
  if (threadIdx.x < n_blocks) {
    block_ex[threadIdx.x] = inclusive - block_sums[threadIdx.x];
  }
  if (threadIdx.x == n_blocks - 1) {
    *total = inclusive;
  }
}

// Scatter: элемент маски, равный 1, перекладывается в свою позицию из scan.
__global__ void ScatterMaskKernel(const int *mask, std::size_t n,
                                  const int *tile_ex, const int *block_ex,
                                  int *out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || mask[i] == 0) {
    return;
  }
  const int block_id = static_cast<int>(i / scan_block);
  out[block_ex[block_id] + tile_ex[i]] = static_cast<int>(i);
}

// Рабочие буферы exclusive scan маски: префиксы внутри тайла, суммы блоков,
// префиксы между блоками и итоговое число единиц.
struct ScanWorkspace {
  DeviceBuffer<int> tile_ex;
  DeviceBuffer<int> block_sums;
  DeviceBuffer<int> block_ex;
  DeviceBuffer<int> total;
};

// Scan-фаза компакции: двухфазный exclusive scan маски — scan внутри тайлов
// и scan сумм блоков. Префиксы внутри тайлов пишет в tile_ex, префиксы между
// блоками в block_ex, итоговое число единиц в total.
int ExclusiveScanMask(const int *mask, std::size_t n, std::size_t n_blocks,
                      ScanWorkspace &ws) {
  ScanMaskKernel<<<n_blocks, scan_block, scan_block * sizeof(int)>>>(
      mask, n, ws.tile_ex.Get(), ws.block_sums.Get());
  CUDA_CHECK(cudaGetLastError());
  ScanBlocksKernel<<<1, n_blocks, n_blocks * sizeof(int)>>>(
      ws.block_sums.Get(), static_cast<int>(n_blocks), ws.block_ex.Get(),
      ws.total.Get());
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

// Scatter-фаза компакции: перекладывает индексы элементов маски, равных 1,
// в позиции, вычисленные scan-фазой; число блоков то же, что в scan-фазе.
int ScatterMaskIndices(std::size_t n, const int *mask, const ScanWorkspace &ws,
                       int *out) {
  const std::size_t n_blocks = (n + scan_block - 1) / scan_block;
  ScatterMaskKernel<<<n_blocks, scan_block>>>(mask, n, ws.tile_ex.Get(),
                                              ws.block_ex.Get(), out);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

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

int SoftmaxCrossEntropyForward(const float *logits, const int *labels,
                               std::size_t batch, std::size_t n,
                               float *row_loss) {
  if (batch == 0 || n == 0) {
    return 1;
  }
  SoftmaxCeForwardKernel<<<batch, block_threads>>>(logits, labels, n, row_loss);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int SoftmaxCrossEntropyBackward(const float *logits, const int *labels,
                                std::size_t batch, std::size_t n,
                                float *dlogits) {
  if (batch == 0 || n == 0) {
    return 1;
  }
  SoftmaxCeBackwardKernel<<<batch, block_threads>>>(logits, labels, batch, n,
                                                    dlogits);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int CompactByMask(const int *mask, std::size_t n, CompactResult *result) {
  if (n == 0) {
    result->count = 0;
    return 0;
  }
  const std::size_t n_blocks = (n + scan_block - 1) / scan_block;
  if (n_blocks > max_scan_blocks) {
    return 1;  // предел описан в заголовке и README
  }
  ScanWorkspace ws{DeviceBuffer<int>(n), DeviceBuffer<int>(n_blocks),
                   DeviceBuffer<int>(n_blocks), DeviceBuffer<int>(1)};
  if (ExclusiveScanMask(mask, n, n_blocks, ws) != 0) {
    return 1;
  }
  int count = 0;
  CUDA_CHECK(
      cudaMemcpy(&count, ws.total.Get(), sizeof(int), cudaMemcpyDeviceToHost));
  result->count = static_cast<std::size_t>(count);
  if (count == 0) {
    return 0;  // список пуст, scatter не нужен
  }
  result->indices = DeviceBuffer<int>(result->count);
  if (ScatterMaskIndices(n, mask, ws, result->indices.Get()) != 0) {
    return 1;
  }
  return 0;
}