// Lab 5: ядро подготовки батча — выборка, нормализация, crop+flip.

#include <cuda_runtime.h>

#include "common.cuh"
#include "config.h"
#include "prepare.cuh"

namespace {

constexpr int block_threads = 256;
constexpr int plane = image_size * image_size;  // 1024 пикселя на канал
constexpr int stride = image_channels * plane;  // 3072 байта на запись
constexpr int pad = crop_pad;  // поле 40x40 вокруг 32x32

// Константы нормализации из config.h в константной памяти устройства;
// загружаются один раз при первом вызове PrepareBatch.
__constant__ float c_norm_mean[image_channels];
__constant__ float c_norm_std[image_channels];

// Один поток на элемент выхода (батч, канал, пиксель).
__global__ void PrepareKernel(const std::uint8_t *pixels, const int *indices,
                              const int *augs, int augment, std::size_t batch,
                              float *out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= batch * stride) {
    return;
  }
  const std::size_t n = i / stride;
  const std::size_t rest = i % stride;
  const int channel = static_cast<int>(rest / plane);
  const std::size_t pos = rest % plane;  // y*32 + x внутри канала
  const std::size_t src =
      indices != nullptr ? static_cast<std::size_t>(indices[n]) : n;
  const int y = static_cast<int>(pos / image_size);
  const int x = static_cast<int>(pos % image_size);
  float value = 0.0f;
  if (augment) {
    // Пиксель crop'а (y, x) лежит в поле 40x40 по адресу (y + dy, x + dx);
    // flip разворачивает строку crop'а. Вне исходных 32x32 — ноль (поле).
    const int dx = augs[n * 3 + 1];
    const int sx = augs[n * 3 + 2] != 0 ? (image_size - 1 - x) + dx : x + dx;
    const int sy = y + augs[n * 3];
    const int oy = sy - pad;
    const int ox = sx - pad;
    if (oy >= 0 && oy < image_size && ox >= 0 && ox < image_size) {
      value = pixels[src * stride + channel * plane + oy * image_size + ox] /
              255.0f;
    }
  } else {
    value = pixels[src * stride + channel * plane + pos] / 255.0f;
  }
  out[i] = (value - c_norm_mean[channel]) / c_norm_std[channel];
}

}  // namespace

int PrepareBatch(const std::uint8_t *pixels, const int *indices,
                 const int *augs, bool augment, std::size_t batch, float *out) {
  if (batch == 0) {
    return 0;
  }
  // Константы нормализации загружаются в константную память один раз.
  static bool constants_loaded = false;
  if (!constants_loaded) {
    CUDA_CHECK(cudaMemcpyToSymbol(c_norm_mean, norm_mean, sizeof(norm_mean)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_norm_std, norm_std, sizeof(norm_std)));
    constants_loaded = true;
  }
  const std::size_t total = batch * stride;
  PrepareKernel<<<(total + block_threads - 1) / block_threads, block_threads>>>(
      pixels, indices, augs, augment ? 1 : 0, batch, out);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}