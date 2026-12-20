// Lab 5: численный тест ядра подготовки батча — выборка из датасета,
// нормализация, crop+flip. Полная семантика сверяется с CPU-эталонной
// реализацией, геометрия — с независимыми свойствами: тождественный crop
// (смещения 4, 4) совпадает с выводом без аугментации, а flip зеркалит
// строки изображения.

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "prepare.cuh"

namespace {

int failures = 0;
constexpr std::size_t record_stride =
    static_cast<std::size_t>(image_channels) * plane_size;  // 3072 байта
constexpr int pad = 4;  // пад поля crop'а (см. prepare.cu)
constexpr float tol = 1e-6f;  // GPU и CPU считают одинаково, допуск — запас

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

}  // namespace

int main() {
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
