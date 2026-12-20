// Lab 5: тест компакции — сравнение с эталонным thrust::exclusive_scan.
// Кейсы: пустая маска, ноль ошибок, все ошибки, случайная маска, длина
// не кратная блоку. Сравниваются длина и весь список индексов.

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>  // CUDA 13: exclusive_scan живёт в scan.h

#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "compact.cuh"

namespace {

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

}  // namespace

int main() {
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