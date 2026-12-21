// Lab 5: численные тесты собственных операций, компакции, подготовки батча и
// сети. Один бинарник на четыре набора; набор выбирается аргументами, без
// аргументов запускаются все четыре.
//
// Использование: test_lab5 [ops|compact|prepare|net]...
//   ops      — LayerNorm и softmax/CE: градиенты против конечных разностей,
//              DUMP-строки для torch-сверки (check_torch.py ops);
//   compact  — компакция маски против эталонного thrust::exclusive_scan;
//   prepare  — подготовка батча против CPU-эталона и геометрических свойств;
//   net      — forward/backward сети, DUMP-строки для check_torch.py net.

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>  // CUDA 13: exclusive_scan живёт в scan.h

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "net.cuh"
#include "ops.cuh"
#include "prepare.cuh"

namespace ops_tests {

constexpr float eps = 1e-5f;
constexpr float fd_step = 1e-3f;  // шаг центральных разностей
constexpr float fd_tol = 5e-3f;  // допуск FD: шум округления ~|f|*eps/h

int failures = 0;

void CopyOrFail(void *dst, const void *src, std::size_t bytes,
                cudaMemcpyKind kind) {
  const cudaError_t err = cudaMemcpy(dst, src, bytes, kind);
  if (err != cudaSuccess) {
    std::printf("FAIL: cudaMemcpy: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

template <typename T>
DeviceBuffer<T> ToDevice(const std::vector<T> &values) {
  DeviceBuffer<T> buf(values.size());
  CopyOrFail(buf.Get(), values.data(), values.size() * sizeof(T),
             cudaMemcpyHostToDevice);
  return buf;
}

template <typename T>
std::vector<T> ToHost(const DeviceBuffer<T> &buf, std::size_t n) {
  std::vector<T> values(n);
  CopyOrFail(values.data(), buf.Get(), n * sizeof(T), cudaMemcpyDeviceToHost);
  return values;
}

// Скалярный функционал: сумма попарных произведений y и dy.
float RowSumProduct(const std::vector<float> &y, const std::vector<float> &dy) {
  float sum = 0.0f;
  for (std::size_t i = 0; i < y.size(); ++i) {
    sum += y[i] * dy[i];
  }
  return sum;
}

// Forward LayerNorm на host-векторах (для конечных разностей): внутри —
// device-буферы, возврат y на хост.
std::vector<float> LayerNormHost(const std::vector<float> &x,
                                 const std::vector<float> &gamma,
                                 const std::vector<float> &beta,
                                 std::size_t batch, std::size_t n) {
  const DeviceBuffer<float> d_x = ToDevice(x);
  const DeviceBuffer<float> d_gamma = ToDevice(gamma);
  const DeviceBuffer<float> d_beta = ToDevice(beta);
  DeviceBuffer<float> d_y(batch * n);
  DeviceBuffer<float> d_mean(batch);
  DeviceBuffer<float> d_rstd(batch);
  LayerNormForward(d_x.Get(), d_gamma.Get(), d_beta.Get(), batch, n, eps,
                   d_y.Get(), d_mean.Get(), d_rstd.Get());
  return ToHost(d_y, batch * n);
}

// Forward softmax/CE на host-векторах (для конечных разностей).
std::vector<float> CrossEntropyHost(const std::vector<float> &logits,
                                    const std::vector<int> &labels) {
  const DeviceBuffer<float> d_logits = ToDevice(logits);
  const DeviceBuffer<int> d_labels = ToDevice(labels);
  DeviceBuffer<float> d_loss(labels.size());
  SoftmaxCrossEntropyForward(d_logits.Get(), d_labels.Get(), labels.size(),
                             logits.size() / labels.size(), d_loss.Get());
  return ToHost(d_loss, labels.size());
}

void FailGradient(const char *name, std::size_t index, float numeric,
                  float analytic) {
  std::printf("FAIL: %s[%zu]: FD=%.6f аналитика=%.6f\n", name, index, numeric,
              analytic);
  ++failures;
}

// Градиент против центральных разностей функционала loss(значения).
void CheckGradient(
    const char *name, const std::vector<float> &grad,
    const std::vector<float> &values,
    const std::function<float(const std::vector<float> &)> &loss) {
  float max_error = 0.0f;
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::vector<float> plus = values;
    std::vector<float> minus = values;
    plus[i] += fd_step;
    minus[i] -= fd_step;
    const float numeric = (loss(plus) - loss(minus)) / (2.0f * fd_step);
    const float error = std::fabs(numeric - grad[i]);
    max_error = std::max(max_error, error);
    if (error > fd_tol) {
      FailGradient(name, i, numeric, grad[i]);
    }
  }
  std::printf("PASS: градиент %s против FD (макс. ошибка %.2e, допуск %.0e)\n",
              name, max_error, fd_tol);
}

void DumpFloats(const char *tag, const std::vector<float> &values) {
  std::printf("DUMP %s", tag);
  for (const float value : values) {
    std::printf(" %.9g", value);
  }
  std::printf("\n");
}

void DumpLabels(const char *tag, const std::vector<int> &labels) {
  std::printf("DUMP %s", tag);
  for (const int label : labels) {
    std::printf(" %d", label);
  }
  std::printf("\n");
}

// Результаты LayerNorm: входы, выходы forward и градиенты — нужны для DUMP.
struct LayerNormResult {
  std::vector<float> x, gamma, beta, dy;
  std::vector<float> y, dx, dgamma, dbeta;
};

// Forward/backward LayerNorm и проверка градиентов конечными разностями.
// Код: 0 — успех, 1 — ошибка CUDA.
int TestLayerNorm(std::mt19937 &gen, LayerNormResult *out) {
  std::normal_distribution<float> noise(0.0f, 1.0f);
  const std::size_t batch = 4;
  const std::size_t n = 16;
  out->x.assign(batch * n, 0.0f);
  out->gamma.assign(n, 0.0f);
  out->beta.assign(n, 0.0f);
  out->dy.assign(batch * n, 0.0f);
  for (float &value : out->x) {
    value = noise(gen);
  }
  for (float &value : out->gamma) {
    value = noise(gen);
  }
  for (float &value : out->beta) {
    value = noise(gen);
  }
  for (float &value : out->dy) {
    value = noise(gen);
  }

  const DeviceBuffer<float> d_x = ToDevice(out->x);
  const DeviceBuffer<float> d_gamma = ToDevice(out->gamma);
  const DeviceBuffer<float> d_beta = ToDevice(out->beta);
  const DeviceBuffer<float> d_dy = ToDevice(out->dy);
  DeviceBuffer<float> d_y(batch * n), d_mean(batch), d_rstd(batch);
  DeviceBuffer<float> d_dx(batch * n), d_dgamma(n), d_dbeta(n);
  if (LayerNormForward(d_x.Get(), d_gamma.Get(), d_beta.Get(), batch, n, eps,
                       d_y.Get(), d_mean.Get(), d_rstd.Get()) != 0 ||
      LayerNormBackward(d_x.Get(), d_dy.Get(), d_gamma.Get(), d_mean.Get(),
                        d_rstd.Get(), batch, n, d_dx.Get(), d_dgamma.Get(),
                        d_dbeta.Get()) != 0) {
    std::printf("FAIL: ошибки CUDA в LayerNorm\n");
    return 1;
  }
  out->y = ToHost(d_y, batch * n);
  out->dx = ToHost(d_dx, batch * n);
  out->dgamma = ToHost(d_dgamma, n);
  out->dbeta = ToHost(d_dbeta, n);

  CheckGradient("dx", out->dx, out->x, [&](const std::vector<float> &values) {
    return RowSumProduct(LayerNormHost(values, out->gamma, out->beta, batch, n),
                         out->dy);
  });
  CheckGradient(
      "dgamma", out->dgamma, out->gamma, [&](const std::vector<float> &values) {
        return RowSumProduct(LayerNormHost(out->x, values, out->beta, batch, n),
                             out->dy);
      });
  CheckGradient(
      "dbeta", out->dbeta, out->beta, [&](const std::vector<float> &values) {
        return RowSumProduct(
            LayerNormHost(out->x, out->gamma, values, batch, n), out->dy);
      });
  return 0;
}

// Результаты softmax/CE: вход, построчные лоссы и градиент по логитам.
struct CeResult {
  std::vector<float> logits, row_loss, dlogits;
  std::vector<int> labels;
};

// Forward/backward softmax/CE и проверка градиента конечными разностями.
// Код: 0 — успех, 1 — ошибка CUDA.
int TestSoftmaxCe(std::mt19937 &gen, CeResult *out) {
  std::normal_distribution<float> noise(0.0f, 1.0f);
  const std::size_t batch = 4;
  const std::size_t classes = 10;
  out->logits.assign(batch * classes, 0.0f);
  out->labels.assign(batch, 0);
  for (float &value : out->logits) {
    value = noise(gen);
  }
  for (int &label : out->labels) {
    label = gen() % classes;
  }
  const DeviceBuffer<float> d_logits = ToDevice(out->logits);
  const DeviceBuffer<int> d_labels = ToDevice(out->labels);
  DeviceBuffer<float> d_row_loss(batch), d_dlogits(batch * classes);
  if (SoftmaxCrossEntropyForward(d_logits.Get(), d_labels.Get(), batch, classes,
                                 d_row_loss.Get()) != 0 ||
      SoftmaxCrossEntropyBackward(d_logits.Get(), d_labels.Get(), batch,
                                  classes, d_dlogits.Get()) != 0) {
    std::printf("FAIL: ошибки CUDA в softmax/cross-entropy\n");
    return 1;
  }
  out->row_loss = ToHost(d_row_loss, batch);
  out->dlogits = ToHost(d_dlogits, batch * classes);
  const std::vector<float> ones(batch, 1.0f / batch);
  CheckGradient("dlogits", out->dlogits, out->logits,
                [&](const std::vector<float> &values) {
                  return RowSumProduct(CrossEntropyHost(values, out->labels),
                                       ones);
                });
  return 0;
}

// Набор целиком: forward/backward, градиенты против FD, DUMP для torch.
// Код: 0 — успех, 1 — расхождение или ошибка CUDA.
int RunSuite() {
  std::mt19937 gen(42);
  LayerNormResult ln;
  if (TestLayerNorm(gen, &ln) != 0) {
    return 1;
  }
  CeResult ce;
  if (TestSoftmaxCe(gen, &ce) != 0) {
    return 1;
  }
  DumpFloats("ln_x", ln.x);
  DumpFloats("ln_gamma", ln.gamma);
  DumpFloats("ln_beta", ln.beta);
  DumpFloats("ln_dy", ln.dy);
  DumpFloats("ln_eps", {eps});
  DumpFloats("ln_y", ln.y);
  DumpFloats("ln_dx", ln.dx);
  DumpFloats("ln_dgamma", ln.dgamma);
  DumpFloats("ln_dbeta", ln.dbeta);
  DumpFloats("ce_logits", ce.logits);
  DumpLabels("ce_labels", ce.labels);
  DumpFloats("ce_row_loss", ce.row_loss);
  DumpFloats("ce_dlogits", ce.dlogits);
  std::printf("тесты операций: провалено %d\n", failures);
  return failures == 0 ? 0 : 1;
}

}  // namespace ops_tests

namespace compact_tests {

int failures = 0;

// Эталонный список: exclusive scan маски через thrust, затем раскладка
// исходных индексов по полученным смещениям.
std::vector<int> ReferenceList(const std::vector<int> &mask) {
  thrust::device_vector<int> d_mask(mask.begin(), mask.end());
  thrust::device_vector<int> d_offsets(mask.size());
  if (!mask.empty()) {
    thrust::exclusive_scan(thrust::device, d_mask.begin(), d_mask.end(),
                           d_offsets.begin(), 0);
  }
  std::vector<int> offsets(mask.size());
  if (!mask.empty()) {
    thrust::copy(thrust::device, d_offsets.begin(), d_offsets.end(),
                 offsets.begin());
  }
  const int count = std::accumulate(mask.begin(), mask.end(), 0);
  std::vector<int> reference(count, -1);
  for (std::size_t i = 0; i < mask.size(); ++i) {
    if (mask[i] != 0) {
      reference[offsets[i]] = static_cast<int>(i);
    }
  }
  return reference;
}

// Один кейс: наш конвейер против эталона; печатает PASS/FAIL с длиной.
void CheckCase(const char *name, const std::vector<int> &mask) {
  // Ядра читают маску только из device-памяти.
  DeviceBuffer<int> d_mask(mask.size());
  if (!mask.empty()) {
    cudaMemcpy(d_mask.Get(), mask.data(), mask.size() * sizeof(int),
               cudaMemcpyHostToDevice);
  }
  CompactResult result;
  const int rc = CompactByMask(d_mask.Get(), mask.size(), &result);
  std::vector<int> got(result.count, -1);
  if (result.count > 0) {
    cudaMemcpy(got.data(), result.indices.Get(), result.count * sizeof(int),
               cudaMemcpyDeviceToHost);
  }
  const std::vector<int> reference = ReferenceList(mask);
  const bool ok = rc == 0 && got == reference;
  std::printf("%s: %s (длина %zu, ожидалось %zu)\n", ok ? "PASS" : "FAIL", name,
              result.count, reference.size());
  if (!ok) {
    ++failures;
  }
}

std::vector<int> RandomMask(std::size_t n, float probability) {
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> coin(0.0f, 1.0f);
  std::vector<int> mask(n);
  for (int &value : mask) {
    value = coin(gen) < probability ? 1 : 0;
  }
  return mask;
}

int RunSuite() {
  CheckCase("пустая маска", {});
  CheckCase("один ноль", {0});
  CheckCase("единица", {1});
  CheckCase("ноль ошибок", std::vector<int>(1000, 0));
  CheckCase("все ошибки", std::vector<int>(1000, 1));
  CheckCase("случайная 1000", RandomMask(1000, 0.3f));
  CheckCase("случайная 769, не кратна блоку", RandomMask(769, 0.5f));
  CheckCase("случайная 5000", RandomMask(5000, 0.5f));
  std::printf("тесты компакции: провалено %d\n", failures);
  return failures == 0 ? 0 : 1;
}

}  // namespace compact_tests

namespace prepare_tests {

constexpr std::size_t record_stride =
    static_cast<std::size_t>(image_channels) * plane_size;  // 3072 байта
constexpr int pad = 4;  // пад поля crop'а (см. prepare.cu)
constexpr float tol = 1e-6f;  // GPU и CPU считают одинаково, допуск — запас

int failures = 0;

void CopyOrFail(void *dst, const void *src, std::size_t bytes,
                cudaMemcpyKind kind) {
  const cudaError_t err = cudaMemcpy(dst, src, bytes, kind);
  if (err != cudaSuccess) {
    std::printf("FAIL: cudaMemcpy: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

template <typename T>
DeviceBuffer<T> ToDevice(const std::vector<T> &values) {
  DeviceBuffer<T> buf(values.size());
  if (!values.empty()) {
    CopyOrFail(buf.Get(), values.data(), values.size() * sizeof(T),
               cudaMemcpyHostToDevice);
  }
  return buf;
}

template <typename T>
std::vector<T> ToHost(const DeviceBuffer<T> &buf, std::size_t count) {
  std::vector<T> values(count);
  if (count > 0) {
    CopyOrFail(values.data(), buf.Get(), count * sizeof(T),
               cudaMemcpyDeviceToHost);
  }
  return values;
}

// Запускает PrepareBatch на device-копиях входных данных.
std::vector<float> RunPrepare(const std::vector<std::uint8_t> &pixels,
                              const std::vector<int> &indices,
                              const std::vector<int> &augs, bool augment,
                              std::size_t batch) {
  const DeviceBuffer<std::uint8_t> d_pixels = ToDevice(pixels);
  const DeviceBuffer<int> d_indices = ToDevice(indices);
  const DeviceBuffer<int> d_augs = ToDevice(augs);
  DeviceBuffer<float> d_out(batch * record_stride);
  if (PrepareBatch(d_pixels.Get(), d_indices.Get(), d_augs.Get(), augment,
                   batch, d_out.Get()) != 0) {
    std::printf("FAIL: PrepareBatch вернул ошибку\n");
    std::exit(1);
  }
  return ToHost(d_out, batch * record_stride);
}

// CPU-эталон PrepareBatch: та же семантика, что описана в prepare.cuh.
void RefPrepare(const std::vector<std::uint8_t> &pixels,
                const std::vector<int> &indices, const std::vector<int> &augs,
                bool augment, std::size_t batch, std::vector<float> *out) {
  out->assign(batch * record_stride, 0.0f);
  for (std::size_t n = 0; n < batch; ++n) {
    const std::size_t src =
        indices.empty() ? n : static_cast<std::size_t>(indices[n]);
    for (int c = 0; c < image_channels; ++c) {
      for (int pos = 0; pos < plane_size; ++pos) {
        const int y = pos / image_size;
        const int x = pos % image_size;
        float value = 0.0f;
        if (augment) {
          const int sx = augs[n * 3 + 2] != 0
                             ? (image_size - 1 - x) + augs[n * 3 + 1]
                             : x + augs[n * 3 + 1];
          const int sy = y + augs[n * 3];
          const int oy = sy - pad;
          const int ox = sx - pad;
          if (oy >= 0 && oy < image_size && ox >= 0 && ox < image_size) {
            value = pixels[src * record_stride + c * plane_size +
                           oy * image_size + ox] /
                    255.0f;
          }
        } else {
          value = pixels[src * record_stride + c * plane_size + pos] / 255.0f;
        }
        (*out)[n * record_stride + c * plane_size + pos] =
            (value - norm_mean[c]) / norm_std[c];
      }
    }
  }
}

// Сравнивает GPU-вывод с эталоном по элементам.
void CheckAgainstRef(const char *name, const std::vector<std::uint8_t> &pixels,
                     const std::vector<int> &indices,
                     const std::vector<int> &augs, bool augment,
                     std::size_t batch) {
  const std::vector<float> got =
      RunPrepare(pixels, indices, augs, augment, batch);
  std::vector<float> ref;
  RefPrepare(pixels, indices, augs, augment, batch, &ref);
  std::size_t bad = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (std::fabs(got[i] - ref[i]) > tol) {
      ++bad;
    }
  }
  if (bad != 0) {
    std::printf("FAIL: %s: %zu элементов отличаться от эталона\n", name, bad);
    ++failures;
  } else {
    std::printf("PASS: %s\n", name);
  }
}

// Свойство 1: crop с окном (4, 4) без flip накрывает ровно исходное
// изображение — вывод должен совпадать с выводом без аугментации.
void CheckIdentityCrop(const std::vector<std::uint8_t> &pixels,
                       std::size_t batch) {
  const std::vector<float> plain = RunPrepare(pixels, {}, {}, false, batch);
  std::vector<int> identity(batch * 3, 0);
  for (std::size_t n = 0; n < batch; ++n) {
    identity[n * 3] = pad;
    identity[n * 3 + 1] = pad;
  }
  const std::vector<float> cropped =
      RunPrepare(pixels, {}, identity, true, batch);
  std::size_t bad = 0;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    if (std::fabs(plain[i] - cropped[i]) > tol) {
      ++bad;
    }
  }
  if (bad != 0) {
    std::printf("FAIL: тождественный crop: %zu элементов отличаться\n", bad);
    ++failures;
  } else {
    std::printf("PASS: тождественный crop совпадает с обычным выводом\n");
  }
}

// Свойство 2: flip при том же окне зеркалит строки: пиксель (y, x) выхода
// равен пикселю (y, 31 - x) обычного вывода.
void CheckMirrorCrop(const std::vector<std::uint8_t> &pixels,
                     std::size_t batch) {
  const std::vector<float> plain = RunPrepare(pixels, {}, {}, false, batch);
  std::vector<int> mirror(static_cast<std::size_t>(batch) * 3, 0);
  for (std::size_t n = 0; n < batch; ++n) {
    mirror[n * 3] = pad;
    mirror[n * 3 + 1] = pad;
    mirror[n * 3 + 2] = 1;
  }
  const std::vector<float> flipped =
      RunPrepare(pixels, {}, mirror, true, batch);
  std::size_t bad = 0;
  for (std::size_t n = 0; n < batch; ++n) {
    for (int c = 0; c < image_channels; ++c) {
      for (int y = 0; y < image_size; ++y) {
        for (int x = 0; x < image_size; ++x) {
          const std::size_t base =
              n * record_stride + static_cast<std::size_t>(c) * plane_size;
          const std::size_t pos = static_cast<std::size_t>(y) * image_size + x;
          const std::size_t mirrored =
              static_cast<std::size_t>(y) * image_size + (image_size - 1 - x);
          if (std::fabs(flipped[base + pos] - plain[base + mirrored]) > tol) {
            ++bad;
          }
        }
      }
    }
  }
  if (bad != 0) {
    std::printf("FAIL: flip-crop: %zu пикселей не зеркальны\n", bad);
    ++failures;
  } else {
    std::printf("PASS: flip-crop зеркалит строки обычного вывода\n");
  }
}

int RunSuite() {
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> pixel_dist(0, 255);
  constexpr std::size_t records = 5;
  std::vector<std::uint8_t> pixels(records * record_stride);
  for (std::uint8_t &value : pixels) {
    value = static_cast<std::uint8_t>(pixel_dist(rng));
  }

  CheckAgainstRef("без аугментации, выборка по индексу", pixels,
                  {4, 0, 2, 1, 3}, {}, false, records);
  CheckAgainstRef("без аугментации, по порядку", pixels, {}, {}, false, 3);
  CheckAgainstRef("crop+flip, граничные смещения", pixels, {2, 1, 0},
                  {0, 0, 0, 8, 8, 1, 0, 8, 0, 8, 0, 1, 2, 5, 1, 6, 1, 0}, true,
                  3);
  CheckAgainstRef("одна запись", pixels, {3}, {4, 3, 1}, true, 1);
  CheckIdentityCrop(pixels, records);
  CheckMirrorCrop(pixels, records);
  std::printf("тесты подготовки батча: провалено %d\n", failures);
  return failures == 0 ? 0 : 1;
}

}  // namespace prepare_tests

namespace net_tests {

// Сегменты и их размеры дублируются в python по тегу meta_sizes; порядок
// совпадает с enum Segment в net.cuh.
constexpr std::size_t seg_size_local[seg_count] = {
    static_cast<std::size_t>(conv_filters[0]) * conv_in_channels[0] *
        conv_kernel[0] * conv_kernel[0],
    static_cast<std::size_t>(conv_filters[0]),
    static_cast<std::size_t>(conv_filters[1]) * conv_in_channels[1] *
        conv_kernel[1] * conv_kernel[1],
    static_cast<std::size_t>(conv_filters[1]),
    static_cast<std::size_t>(conv_filters[2]) * conv_in_channels[2] *
        conv_kernel[2] * conv_kernel[2],
    static_cast<std::size_t>(conv_filters[2]),
    static_cast<std::size_t>(conv_filters[3]) * conv_in_channels[3] *
        conv_kernel[3] * conv_kernel[3],
    static_cast<std::size_t>(conv_filters[3]),
    static_cast<std::size_t>(conv_filters[4]) * conv_in_channels[4] *
        conv_kernel[4] * conv_kernel[4],
    static_cast<std::size_t>(conv_filters[4]),
    static_cast<std::size_t>(lin1_out) * flatten_dim,
    static_cast<std::size_t>(lin1_out),
    static_cast<std::size_t>(lin1_out),
    static_cast<std::size_t>(lin1_out),
    static_cast<std::size_t>(lin2_out) * lin1_out,
    static_cast<std::size_t>(lin2_out),
    static_cast<std::size_t>(num_classes) * lin2_out,
    static_cast<std::size_t>(num_classes)};

constexpr std::size_t param_total_local = [] {
  std::size_t sum = 0;
  for (std::size_t i = 0; i < seg_count; ++i) {
    sum += seg_size_local[i];
  }
  return sum;
}();

void DumpFloats(const char *tag, const float *data, std::size_t count) {
  std::printf("DUMP %s", tag);
  for (std::size_t i = 0; i < count; ++i) {
    std::printf(" %.9g", data[i]);
  }
  std::printf("\n");
}

void DumpInts(const char *tag, const std::vector<int> &values) {
  std::printf("DUMP %s", tag);
  for (const int value : values) {
    std::printf(" %d", value);
  }
  std::printf("\n");
}

std::vector<float> ToHost(const DeviceBuffer<float> &buf, std::size_t count) {
  std::vector<float> host(count);
  cudaMemcpy(host.data(), buf.Get(), count * sizeof(float),
             cudaMemcpyDeviceToHost);
  return host;
}

// DUMP мета-данных, весов и активаций forward: стадии, линейные слои, логиты.
void DumpForward(Network &net, const std::vector<float> &x,
                 const std::vector<int> &labels, std::size_t batch) {
  std::vector<int> sizes(seg_count);
  for (std::size_t i = 0; i < seg_count; ++i) {
    sizes[i] = static_cast<int>(seg_size_local[i]);
  }
  DumpInts("meta_sizes", sizes);
  DumpInts("meta_labels", labels);
  DumpFloats("w_params", ToHost(net.params, param_total_local).data(),
             param_total_local);
  DumpFloats("fwd_x", x.data(), x.size());
  for (int i = 0; i < 5; ++i) {
    // Выход стадии i: pool-стадия — stage[i], без pool — conv[i].
    const DeviceBuffer<float> &out = conv_pool[i] ? net.stage[i] : net.conv[i];
    const std::size_t side = stage_size[i];
    const std::size_t count = batch * conv_filters[i] * side * side;
    char tag[16];
    std::snprintf(tag, sizeof(tag), "fwd_stage%d", i);
    DumpFloats(tag, ToHost(out, count).data(), count);
  }
  DumpFloats("fwd_lin1", ToHost(net.lin1, batch * lin1_out).data(),
             batch * lin1_out);
  DumpFloats("fwd_lin1n", ToHost(net.lin1n, batch * lin1_out).data(),
             batch * lin1_out);
  DumpFloats("fwd_lin2", ToHost(net.lin2, batch * lin2_out).data(),
             batch * lin2_out);
  DumpFloats("fwd_logits", ToHost(net.logits, batch * num_classes).data(),
             batch * num_classes);
}

// Срез градиента каждого сегмента: 64 индекса с равным шагом плюс сами
// индексы (torch-эталон берёт те же позиции).
void DumpGradSlices(const Network &net) {
  const std::vector<float> grads = ToHost(net.grads, param_total_local);
  for (std::size_t seg = 0; seg < seg_count; ++seg) {
    const std::size_t size = seg_size_local[seg];
    const std::size_t step = size < 64 ? 1 : size / 64;
    std::vector<int> indices;
    std::vector<float> values;
    for (std::size_t k = 0; k < 64 && k * step < size; ++k) {
      indices.push_back(static_cast<int>(k * step));
      values.push_back(grads[net.seg_off[seg] + k * step]);
    }
    char tag[24];
    std::snprintf(tag, sizeof(tag), "grad_idx%zu", seg);
    DumpInts(tag, indices);
    std::snprintf(tag, sizeof(tag), "grad_seg%zu", seg);
    DumpFloats(tag, values.data(), values.size());
  }
}

// Набор: forward и backward на детерминированных входы и весах, DUMP-строки.
// Код: 0 — успех, 1 — ошибка CUDA.
int RunSuite() {
  constexpr std::size_t batch = 2;
  Network net;
  if (InitNetwork(&net, batch) != 0) {
    std::printf("FAIL: инициализация сети\n");
    return 1;
  }
  if (InitRandomWeights(net, 42) != 0) {
    std::printf("FAIL: инициализация весов\n");
    return 1;
  }

  std::mt19937 gen(7);
  std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
  std::vector<float> x(batch * image_channels * image_size * image_size);
  for (float &value : x) {
    value = noise(gen);
  }
  std::vector<int> labels(batch);
  for (int &label : labels) {
    label = static_cast<int>(gen() % num_classes);
  }
  DeviceBuffer<float> d_x(x.size());
  cudaMemcpy(d_x.Get(), x.data(), x.size() * sizeof(float),
             cudaMemcpyHostToDevice);
  DeviceBuffer<int> d_labels(labels.size());
  cudaMemcpy(d_labels.Get(), labels.data(), labels.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  if (ForwardNetwork(net, d_x.Get()) != 0) {
    std::printf("FAIL: forward сети\n");
    return 1;
  }
  if (BackwardNetwork(net, d_labels.Get()) != 0) {
    std::printf("FAIL: backward сети\n");
    return 1;
  }
  DumpForward(net, x, labels, batch);
  DumpGradSlices(net);
  std::printf("тест сети: DUMP готов\n");
  DestroyNetwork(&net);
  return 0;
}

}  // namespace net_tests

int main(int argc, char **argv) {
  const std::vector<std::string> all = {"ops", "compact", "prepare", "net"};
  std::vector<std::string> wanted = all;
  if (argc > 1) {
    wanted.clear();
    for (int i = 1; i < argc; ++i) {
      wanted.emplace_back(argv[i]);
    }
  }
  int code = 0;
  for (const std::string &suite : wanted) {
    int rc;
    if (suite == "ops") {
      rc = ops_tests::RunSuite();
    } else if (suite == "compact") {
      rc = compact_tests::RunSuite();
    } else if (suite == "prepare") {
      rc = prepare_tests::RunSuite();
    } else if (suite == "net") {
      rc = net_tests::RunSuite();
    } else {
      std::printf("неизвестный набор: %s (ожидалось ops|compact|prepare|net)\n",
                  suite.c_str());
      return 2;
    }
    code |= rc;
  }
  return code == 0 ? 0 : 1;
}