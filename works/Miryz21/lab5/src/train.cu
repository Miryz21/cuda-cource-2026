// Lab 5: цикл обучения: тасовка батчей (зерно ГСЧ), подготовка батча на GPU
// (выборка, нормализация, опциональный crop+flip), forward/backward, шаг SGD
// с импульсом. Loss копится на GPU и снимается с хоста раз в эпоху; неполный
// хвостовой батч обрабатывается пересозданием буферов под его размер.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "checkpoint.cuh"
#include "common.cuh"
#include "config.h"
#include "data.cuh"
#include "net.cuh"
#include "prepare.cuh"
#include "softmax_ce.cuh"
#include "train.cuh"

namespace {

constexpr int block_threads = 256;
constexpr std::size_t pixel_stride =
    static_cast<std::size_t>(image_channels) * plane_size;  // 3072 байта
constexpr int crop_offsets = 2 * crop_pad + 1;  // dy/dx: 0..8 в поле 40x40

// Расписание learning rate: ступенчатое убывание — lr делится пополам на
// 60% и 85% эпох (пороги и множитель подобраны на validation, таблица в
// README).
float LrAtEpoch(int epoch, const TrainConfig &cfg) {
  float lr = cfg.learning_rate;
  if (epoch >= cfg.epochs * 17 / 20) {
    lr *= 0.25f;
  } else if (epoch >= cfg.epochs * 3 / 5) {
    lr *= 0.5f;
  }
  return lr;
}

// Сумма построчных лоссов батча: редьюс по блоку и один atomicAdd в
// аккумулятор эпохи.
__global__ void LossSumKernel(const float *row_loss, std::size_t batch,
                              float *total) {
  __shared__ float red[32];
  float partial = 0.0f;
  for (std::size_t i = threadIdx.x; i < batch; i += blockDim.x) {
    partial += row_loss[i];
  }
  const float sum = BlockReduceSum(partial, red);
  if (threadIdx.x == 0) {
    atomicAdd(total, sum);
  }
}

// Массивы батча для загрузки на GPU: индексы выборки, метки, параметры
// аугментации (если включена).
struct BatchArrays {
  std::vector<int> indices;
  std::vector<int> labels;
  std::vector<int> augs;
};

// Заполняет массивы батча: примеры order[begin..begin+size), метки из
// датасета, параметры crop+flip из rng (порядок детерминирован зерном).
void FillBatchArrays(const Dataset &ds, const std::vector<std::size_t> &order,
                     std::size_t begin, std::size_t size, bool augment,
                     std::mt19937 &rng, BatchArrays *out) {
  out->indices.resize(size);
  out->labels.resize(size);
  out->augs.resize(augment ? size * 3 : 0);
  for (std::size_t k = 0; k < size; ++k) {
    const std::size_t idx = order[begin + k];
    out->indices[k] = static_cast<int>(idx);
    out->labels[k] = static_cast<int>(ds.fine[idx]);
    if (augment) {
      out->augs[k * 3] = static_cast<int>(rng() % crop_offsets);
      out->augs[k * 3 + 1] = static_cast<int>(rng() % crop_offsets);
      out->augs[k * 3 + 2] = static_cast<int>(rng() % 2);
    }
  }
}

// Контекст обучения: датасет, сеть и device-буферы, общие для всех эпох.
struct TrainContext {
  const Dataset *ds = nullptr;
  Network net;
  DeviceBuffer<std::uint8_t> d_pixels;
  DeviceBuffer<int> d_indices;
  DeviceBuffer<int> d_labels;
  DeviceBuffer<int> d_augs;
  DeviceBuffer<float> d_batch_in;
  DeviceBuffer<float> d_row_loss;
  DeviceBuffer<float> d_loss_total;
};

// Один батч: загрузка индексов/меток/аугментаций, подготовка входа,
// forward, loss, backward, шаг SGD (augment и momentum — из req.config).
// Код: 0 — успех, 1 — ошибка.
int RunBatch(TrainContext &ctx, const std::vector<std::size_t> &order,
             std::size_t begin, std::size_t size, std::mt19937 &rng, float lr,
             const TrainRequest &req) {
  const bool augment = req.config.augment;
  BatchArrays arrays;
  FillBatchArrays(*ctx.ds, order, begin, size, augment, rng, &arrays);
  CUDA_CHECK(cudaMemcpy(ctx.d_indices.Get(), arrays.indices.data(),
                        size * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ctx.d_labels.Get(), arrays.labels.data(),
                        size * sizeof(int), cudaMemcpyHostToDevice));
  if (augment) {
    CUDA_CHECK(cudaMemcpy(ctx.d_augs.Get(), arrays.augs.data(),
                          size * 3 * sizeof(int), cudaMemcpyHostToDevice));
  }
  if (EnsureBatchSize(ctx.net, size) != 0) {
    return 1;
  }
  const int *augs = augment ? ctx.d_augs.Get() : nullptr;
  if (PrepareBatch(ctx.d_pixels.Get(), ctx.d_indices.Get(), augs, augment, size,
                   ctx.d_batch_in.Get()) != 0) {
    return 1;
  }
  if (ForwardNetwork(ctx.net, ctx.d_batch_in.Get()) != 0) {
    return 1;
  }
  if (SoftmaxCrossEntropyForward(ctx.net.logits.Get(), ctx.d_labels.Get(), size,
                                 num_classes, ctx.d_row_loss.Get()) != 0) {
    return 1;
  }
  LossSumKernel<<<1, block_threads>>>(ctx.d_row_loss.Get(), size,
                                      ctx.d_loss_total.Get());
  CUDA_CHECK(cudaGetLastError());
  if (BackwardNetwork(ctx.net, ctx.d_labels.Get()) != 0) {
    return 1;
  }
  return SgdMomentumStep(ctx.net, lr, req.config.momentum) == 0 ? 0 : 1;
}

// Одна эпоха: тасовка, все батчи, средний loss по датасету.
// Код: 0 — успех, 1 — ошибка.
int RunEpoch(TrainContext &ctx, std::vector<std::size_t> &order,
             std::mt19937 &rng, const TrainRequest &req, float lr,
             float *epoch_loss) {
  std::shuffle(order.begin(), order.end(), rng);
  CUDA_CHECK(cudaMemsetAsync(ctx.d_loss_total.Get(), 0, sizeof(float)));
  const std::size_t bs = req.config.batch_size;
  for (std::size_t b = 0; b < BatchCount(ctx.ds->count, bs); ++b) {
    const std::size_t begin = b * bs;
    const std::size_t size = std::min(bs, ctx.ds->count - begin);
    if (RunBatch(ctx, order, begin, size, rng, lr, req) != 0) {
      return 1;
    }
  }
  CUDA_CHECK(cudaMemcpy(epoch_loss, ctx.d_loss_total.Get(), sizeof(float),
                        cudaMemcpyDeviceToHost));
  *epoch_loss /= static_cast<float>(ctx.ds->count);
  return 0;
}

// Инициализация сети, весов и буферов контекста. Код: 0 — успех, 1 — ошибка.
int InitTraining(TrainContext *ctx, const TrainRequest &req) {
  if (InitNetwork(&ctx->net, req.config.batch_size) != 0 ||
      InitRandomWeights(ctx->net, req.config.seed) != 0) {
    return 1;
  }
  const std::size_t pixels = ctx->ds->count * pixel_stride;
  ctx->d_pixels = DeviceBuffer<std::uint8_t>(pixels);
  CUDA_CHECK(cudaMemcpy(ctx->d_pixels.Get(), ctx->ds->pixels.data(), pixels,
                        cudaMemcpyHostToDevice));
  const std::size_t bs = req.config.batch_size;
  ctx->d_indices = DeviceBuffer<int>(bs);
  ctx->d_labels = DeviceBuffer<int>(bs);
  ctx->d_augs = DeviceBuffer<int>(bs * 3);
  ctx->d_batch_in = DeviceBuffer<float>(bs * pixel_stride);
  ctx->d_row_loss = DeviceBuffer<float>(bs);
  ctx->d_loss_total = DeviceBuffer<float>(1);
  return 0;
}

}  // namespace

int RunTraining(const TrainRequest &req) {
  Dataset ds;
  if (LoadCifarDataset(req.input, &ds) != 0) {
    std::cerr << "не удалось загрузить обучающий датасет: " << req.input
              << "\n";
    return 2;
  }
  TrainContext ctx;
  ctx.ds = &ds;
  if (InitTraining(&ctx, req) != 0) {
    DestroyNetwork(&ctx.net);
    std::cerr << "не удалось инициализировать обучение\n";
    return 1;
  }
  std::mt19937 rng(req.config.seed);
  std::vector<std::size_t> order(ds.count);
  std::iota(order.begin(), order.end(), 0);
  const auto start = std::chrono::steady_clock::now();
  for (int epoch = 0; epoch < req.config.epochs; ++epoch) {
    float loss = 0.0f;
    const float lr = LrAtEpoch(epoch, req.config);
    if (RunEpoch(ctx, order, rng, req, lr, &loss) != 0) {
      DestroyNetwork(&ctx.net);
      std::cerr << "ошибка эпохи " << epoch + 1 << "\n";
      return 1;
    }
    // endl flushing the line: progress is visible even when stdout is
    // redirected to a file.
    std::cout << "эпоха " << epoch + 1 << "/" << req.config.epochs
              << ": train loss " << loss << ", lr " << lr << std::endl;
  }
  const auto finish = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(finish - start).count();
  const std::vector<float> params = CopyParamsToHost(ctx.net);
  DestroyNetwork(&ctx.net);
  if (WriteCheckpoint(req.output, params) != 0) {
    std::cerr << "не удалось записать чекпоинт: " << req.output << "\n";
    return 1;
  }
  std::cout << std::fixed << std::setprecision(1) << "обучение: " << seconds
            << " с, чекпоинт " << req.output << " (" << params.size()
            << " параметров)\n";
  return 0;
}