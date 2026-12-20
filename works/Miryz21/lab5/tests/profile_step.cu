// Lab 5: профиль одного шага обучения по фазам (lab5.md «Обязательное
// профилирование»): подготовка и передача данных, подготовка батча на GPU,
// forward+loss, backward, обновление SGD. Границы фаз разделаны
// cudaDeviceSynchronize: конвейер последователен, поэтому синхронизация даёт
// истинную длительность каждой фазы. Шаг повторяет порядок RunBatch из
// train.cu и вызывает тот же публичный API; сумматор лосса эпохи (одно
// маленькое ядро) в фазы не выделен — его доля ничтожна.
//
// Запуск (из works/Miryz21/lab5; сборка как в tests/run_tests.sh):
//   build/profile_step <датасет.bin> <число шагов> <батч> [--augment]

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "data.cuh"
#include "net.cuh"
#include "prepare.cuh"
#include "softmax_ce.cuh"

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(const Clock::time_point &start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

double Mean(const std::vector<double> &values) {
  return std::accumulate(values.begin(), values.end(), 0.0) /
         static_cast<double>(values.size());
}

double StdDev(const std::vector<double> &values, double mean) {
  double sum = 0.0;
  for (const double value : values) {
    sum += (value - mean) * (value - mean);
  }
  return std::sqrt(sum / static_cast<double>(values.size()));
}

// Контекст шагов: датасет, сеть и device-буферы под полный батч.
struct ProfileContext {
  const Dataset *ds = nullptr;
  Network *net = nullptr;
  DeviceBuffer<std::uint8_t> d_pixels;
  DeviceBuffer<int> d_indices;
  DeviceBuffer<int> d_labels;
  DeviceBuffer<int> d_augs;
  DeviceBuffer<float> d_batch_in;
  DeviceBuffer<float> d_row_loss;
  std::mt19937 rng{42};
  std::vector<std::size_t> order;
  std::size_t cursor = 0;
};

// Длительности пяти фаз одного шага, миллисекунды.
struct StepTimings {
  double data = 0.0;  // заполнение массивов на хосте и H2D-передача
  double prepare = 0.0;  // PrepareBatch на GPU
  double forward = 0.0;  // forward сети и softmax/CE
  double backward = 0.0;
  double update = 0.0;  // SGD с импульсом
};

// Сдвигает курсор на батч; в конце датасета перетасовывает порядок.
void AdvanceOrder(ProfileContext &ctx, std::size_t batch) {
  if (ctx.cursor + batch > ctx.ds->count) {
    std::shuffle(ctx.order.begin(), ctx.order.end(), ctx.rng);
    ctx.cursor = 0;
  }
  ctx.cursor += batch;
}

// Заполняет индексы/метки/аугментации на хосте и передаёт на GPU — фаза
// «данные». Код: 0 — успех, 1 — ошибка CUDA.
int UploadBatch(ProfileContext &ctx, std::size_t begin, std::size_t size,
                bool augment) {
  std::vector<int> indices(size);
  std::vector<int> labels(size);
  std::vector<int> augs(augment ? size * 3 : 0);
  for (std::size_t k = 0; k < size; ++k) {
    const std::size_t idx = ctx.order[begin + k];
    indices[k] = static_cast<int>(idx);
    labels[k] = static_cast<int>(ctx.ds->fine[idx]);
    if (augment) {
      augs[k * 3] = static_cast<int>(ctx.rng() % (2 * crop_pad + 1));
      augs[k * 3 + 1] = static_cast<int>(ctx.rng() % (2 * crop_pad + 1));
      augs[k * 3 + 2] = static_cast<int>(ctx.rng() % 2);
    }
  }
  CUDA_CHECK(cudaMemcpy(ctx.d_indices.Get(), indices.data(), size * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ctx.d_labels.Get(), labels.data(), size * sizeof(int),
                        cudaMemcpyHostToDevice));
  if (augment) {
    CUDA_CHECK(cudaMemcpy(ctx.d_augs.Get(), augs.data(), size * 3 * sizeof(int),
                          cudaMemcpyHostToDevice));
  }
  return 0;
}

// Один шаг конвейера: пять фаз с синхронизацией на границах. lr и импульс —
// дефолты config.h. Код: 0 — успех, 1 — ошибка.
int RunProfileStep(ProfileContext &ctx, std::size_t begin, std::size_t size,
                   bool augment, StepTimings *out) {
  auto start = Clock::now();
  if (UploadBatch(ctx, begin, size, augment) != 0) {
    return 1;
  }
  out->data = MsSince(start);

  start = Clock::now();
  const int *augs = augment ? ctx.d_augs.Get() : nullptr;
  if (PrepareBatch(ctx.d_pixels.Get(), ctx.d_indices.Get(), augs, augment, size,
                   ctx.d_batch_in.Get()) != 0) {
    return 1;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  out->prepare = MsSince(start);

  start = Clock::now();
  if (ForwardNetwork(*ctx.net, ctx.d_batch_in.Get()) != 0 ||
      SoftmaxCrossEntropyForward(ctx.net->logits.Get(), ctx.d_labels.Get(),
                                 size, num_classes,
                                 ctx.d_row_loss.Get()) != 0) {
    return 1;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  out->forward = MsSince(start);

  start = Clock::now();
  if (BackwardNetwork(*ctx.net, ctx.d_labels.Get()) != 0) {
    return 1;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  out->backward = MsSince(start);

  start = Clock::now();
  if (SgdMomentumStep(*ctx.net, 0.01f, 0.9f) != 0) {
    return 1;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  out->update = MsSince(start);
  return 0;
}

// Таблица «фаза — среднее — стандартное отклонение — доля» по собранным шагам.
void PrintReport(std::size_t batch, bool augment, int steps,
                 const std::vector<StepTimings> &all) {
  const char *names[5] = {"данные+передача", "подготовка (GPU)", "forward+loss",
                          "backward", "обновление (SGD)"};
  const double StepTimings::*fields[5] = {
      &StepTimings::data, &StepTimings::prepare, &StepTimings::forward,
      &StepTimings::backward, &StepTimings::update};
  std::printf("батч %zu, аугментация %s, шагов %d (без прогрева)\n", batch,
              augment ? "вкл" : "выкл", steps);
  std::printf("%-20s %10s %12s %10s\n", "фаза", "среднее, мс", "std, мс",
              "доля, %");
  double total_mean = 0.0;
  for (int p = 0; p < 5; ++p) {
    std::vector<double> values;
    values.reserve(all.size());
    for (const StepTimings &timings : all) {
      values.push_back(timings.*(fields[p]));
    }
    total_mean += Mean(values);
  }
  for (int p = 0; p < 5; ++p) {
    std::vector<double> values;
    values.reserve(all.size());
    for (const StepTimings &timings : all) {
      values.push_back(timings.*(fields[p]));
    }
    const double mean = Mean(values);
    std::printf("%-20s %10.3f %12.3f %10.1f\n", names[p], mean,
                StdDev(values, mean), 100.0 * mean / total_mean);
  }
  std::printf("%-20s %10.3f\n", "шаг всего", total_mean);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::printf(
        "использование: profile_step <датасет.bin> <шагов> <батч> "
        "[--augment]\n");
    return 2;
  }
  const std::string path = argv[1];
  const int steps = std::atoi(argv[2]);
  const std::size_t batch = static_cast<std::size_t>(std::atoll(argv[3]));
  const bool augment = argc > 4 && std::string(argv[4]) == "--augment";

  Dataset ds;
  if (LoadCifarDataset(path, &ds) != 0) {
    std::fprintf(stderr, "не удалось загрузить датасет: %s\n", path.c_str());
    return 2;
  }
  Network net;
  ProfileContext ctx;
  ctx.ds = &ds;
  ctx.net = &net;
  if (InitNetwork(&net, batch) != 0 || InitRandomWeights(net, 42) != 0) {
    std::fprintf(stderr, "не удалось инициализировать сеть\n");
    return 1;
  }
  const std::size_t pixels =
      ds.count * static_cast<std::size_t>(image_channels) * plane_size;
  ctx.d_pixels = DeviceBuffer<std::uint8_t>(pixels);
  CUDA_CHECK(cudaMemcpy(ctx.d_pixels.Get(), ds.pixels.data(), pixels,
                        cudaMemcpyHostToDevice));
  ctx.d_indices = DeviceBuffer<int>(batch);
  ctx.d_labels = DeviceBuffer<int>(batch);
  ctx.d_augs = DeviceBuffer<int>(batch * 3);
  ctx.d_batch_in = DeviceBuffer<float>(batch * image_channels * plane_size);
  ctx.d_row_loss = DeviceBuffer<float>(batch);
  ctx.order.resize(ds.count);
  std::iota(ctx.order.begin(), ctx.order.end(), 0);

  constexpr int warmup = 10;  // первые шаги отбрасываются (алгоритмы cuDNN)
  std::vector<StepTimings> all;
  all.reserve(static_cast<std::size_t>(steps));
  for (int i = -warmup; i < steps; ++i) {
    AdvanceOrder(ctx, batch);
    StepTimings timings;
    if (RunProfileStep(ctx, ctx.cursor - batch, batch, augment, &timings) !=
        0) {
      DestroyNetwork(&net);
      return 1;
    }
    if (i >= 0) {
      all.push_back(timings);
    }
  }
  PrintReport(batch, augment, steps, all);
  DestroyNetwork(&net);
  return 0;
}
