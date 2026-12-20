// Lab 5: ядра exclusive scan маски и scatter индексов (компакция на GPU).

#include <cuda_runtime.h>

#include <cstddef>

#include "common.cuh"
#include "compact.cuh"

namespace {

constexpr int scan_block = 256;  // потоков в блоке скана
constexpr int max_scan_blocks = 1024;  // предел числа блоков в scan сумм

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

}  // namespace

int CompactByMask(const int *mask, std::size_t n, CompactResult *result) {
  if (n == 0) {
    result->count = 0;
    return 0;
  }
  const std::size_t n_blocks = (n + scan_block - 1) / scan_block;
  if (n_blocks > max_scan_blocks) {
    return 1;  // предел описан в заголовке и README
  }
  DeviceBuffer<int> tile_ex(n);
  DeviceBuffer<int> block_sums(n_blocks);
  DeviceBuffer<int> block_ex(n_blocks);
  DeviceBuffer<int> total(1);
  ScanMaskKernel<<<n_blocks, scan_block, scan_block * sizeof(int)>>>(
      mask, n, tile_ex.Get(), block_sums.Get());
  CUDA_CHECK(cudaGetLastError());
  ScanBlocksKernel<<<1, n_blocks, n_blocks * sizeof(int)>>>(
      block_sums.Get(), static_cast<int>(n_blocks), block_ex.Get(),
      total.Get());
  CUDA_CHECK(cudaGetLastError());
  int count = 0;
  CUDA_CHECK(
      cudaMemcpy(&count, total.Get(), sizeof(int), cudaMemcpyDeviceToHost));
  result->count = static_cast<std::size_t>(count);
  if (count == 0) {
    return 0;  // список пуст,scatter не нужен
  }
  result->indices = DeviceBuffer<int>(result->count);
  ScatterMaskKernel<<<n_blocks, scan_block>>>(
      mask, n, tile_ex.Get(), block_ex.Get(), result->indices.Get());
  CUDA_CHECK(cudaGetLastError());
  return 0;
}