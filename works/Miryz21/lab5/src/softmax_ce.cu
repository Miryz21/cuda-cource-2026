// Lab 5: ядра устойчивых softmax/cross-entropy с backward.

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "common.cuh"
#include "softmax_ce.cuh"

namespace {

constexpr int block_threads = 256;  // потоков в блоке на строку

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

}  // namespace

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