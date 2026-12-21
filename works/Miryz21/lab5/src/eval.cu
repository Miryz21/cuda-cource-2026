// Lab 5: eval: загрузка чекпоинта, forward кусками по датасету, argmax в
// предсказания, маска ошибок и компакция индексов (CompactByMask: scan и
// scatter на GPU). Веса не обновляются.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "eval.cuh"
#include "io.cuh"
#include "net.cuh"
#include "ops.cuh"
#include "prepare.cuh"

namespace {

// Размер куска forward: буферы активаций пропорциональны батчу, а раннер
// ограничивает VRAM 512 МиБ на вызов; 64 держит запас.
constexpr std::size_t eval_chunk = 64;
constexpr int block_threads = 256;
constexpr std::size_t pixel_stride =
    static_cast<std::size_t>(image_channels) * plane_size;  // 3072 байта

// Argmax по строке логитов: поток на строку.
__global__ void ArgmaxKernel(const float *logits, std::size_t batch, int n,
                             int *out) {
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (row >= batch) {
    return;
  }
  const float *ptr = logits + row * n;
  int best = 0;
  float best_value = ptr[0];
  for (int j = 1; j < n; ++j) {
    if (ptr[j] > best_value) {
      best_value = ptr[j];
      best = j;
    }
  }
  out[row] = best;
}

// Пишет целые значения по одному на строку. Код: 0 — успех, 1 — ошибка файла.
int WriteLines(const std::string &path, const std::vector<int> &values) {
  std::ofstream out(path);
  if (!out) {
    return 1;
  }
  for (const int value : values) {
    out << value << "\n";
  }
  return out.good() ? 0 : 1;
}

// Маска ошибок (1 — предсказание не совпало с меткой) и компакция индексов
// на GPU; список пишем в path. Код: 0 — успех, 1 — ошибка.
int WriteErrorList(const Dataset &ds, const std::vector<int> &preds,
                   const std::string &path) {
  const std::size_t count = ds.count;
  std::vector<int> mask(count);
  for (std::size_t i = 0; i < count; ++i) {
    mask[i] = preds[i] == static_cast<int>(ds.fine[i]) ? 0 : 1;
  }
  DeviceBuffer<int> d_mask(count);
  CUDA_CHECK(cudaMemcpy(d_mask.Get(), mask.data(), count * sizeof(int),
                        cudaMemcpyHostToDevice));
  CompactResult compact;
  if (CompactByMask(d_mask.Get(), count, &compact) != 0) {
    return 1;
  }
  std::vector<int> indices(compact.count);
  if (compact.count > 0) {
    CUDA_CHECK(cudaMemcpy(indices.data(), compact.indices.Get(),
                          compact.count * sizeof(int), cudaMemcpyDeviceToHost));
  }
  return WriteLines(path, indices);
}

// Forward по всему датасету кусками по eval_chunk; предсказания в порядке
// входа. Пиксели переводятся на GPU кусками вместе с forward: весь датасет
// в VRAM не держим, иначе VRAM растёт с размером набора и упирается в лимит
// раннера. pixels — хост-буфер пикселей (stride 3072 байта на запись).
// Код: 0 — успех, 1 — ошибка CUDA.
int PredictDataset(Network &net, const std::uint8_t *pixels, std::size_t count,
                   std::vector<int> *preds) {
  preds->assign(count, 0);
  if (count == 0) {
    return 0;
  }
  DeviceBuffer<std::uint8_t> d_chunk(eval_chunk * pixel_stride);
  DeviceBuffer<float> d_batch_in(eval_chunk * pixel_stride);
  DeviceBuffer<int> d_preds(eval_chunk);
  for (std::size_t offset = 0; offset < count; offset += eval_chunk) {
    const std::size_t size = std::min(eval_chunk, count - offset);
    CUDA_CHECK(cudaMemcpy(d_chunk.Get(), pixels + offset * pixel_stride,
                          size * pixel_stride, cudaMemcpyHostToDevice));
    if (EnsureBatchSize(net, size) != 0) {
      return 1;
    }
    if (PrepareBatch(d_chunk.Get(), nullptr, nullptr, false, size,
                     d_batch_in.Get()) != 0 ||
        ForwardNetwork(net, d_batch_in.Get()) != 0) {
      return 1;
    }
    ArgmaxKernel<<<(size + block_threads - 1) / block_threads, block_threads>>>(
        net.logits.Get(), size, num_classes, d_preds.Get());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(preds->data() + offset, d_preds.Get(),
                          size * sizeof(int), cudaMemcpyDeviceToHost));
  }
  return 0;
}

}  // namespace

int RunEval(const EvalRequest &req) {
  Dataset ds;
  if (LoadCifarDataset(req.input, &ds) != 0) {
    std::cerr << "не удалось загрузить eval-датасет: " << req.input << "\n";
    return 2;
  }
  std::vector<float> params;
  const int read = ReadCheckpoint(req.checkpoint, NetworkParamCount(), &params);
  if (read != 0) {
    std::cerr << "чекпоинт отсутствует, пуст или повреждён: " << req.checkpoint
              << "\n";
    return 2;
  }
  Network net;
  const std::size_t chunk = std::min(eval_chunk, ds.count);
  if (InitNetwork(&net, chunk) != 0 || CopyParamsFromHost(net, params) != 0) {
    DestroyNetwork(&net);
    std::cerr << "не удалось инициализировать сеть из чекпоинта\n";
    return 1;
  }
  std::vector<int> preds;
  const int predicted = PredictDataset(net, ds.pixels.data(), ds.count, &preds);
  DestroyNetwork(&net);
  if (predicted != 0) {
    std::cerr << "ошибка предсказаний\n";
    return 1;
  }
  if (WriteLines(req.output, preds) != 0) {
    std::cerr << "не удалось записать предсказания: " << req.output << "\n";
    return 1;
  }
  if (!req.errors_out.empty() &&
      WriteErrorList(ds, preds, req.errors_out) != 0) {
    std::cerr << "не удалось записать список ошибок: " << req.errors_out
              << "\n";
    return 1;
  }
  return 0;
}