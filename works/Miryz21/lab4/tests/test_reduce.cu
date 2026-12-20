// Lab 4: отдельная проверка Reduce средней MSE по батчу (lab4.md, строка 29).
// MseKernel проверяется через публичный Loss. Формы данных по заданию:
// один элемент, неполный блок (n < kThreads), данные больше блока
// (n > kThreads), случайные данные. Ядро одноблоковое: при n > kThreads
// потоки копят элементы с шагом blockDim.x (частичные суммы), которые
// объединяются деревом в shared memory — «частичные результаты объединяются
// на GPU» (строка 18 задания). Плюс побитовая детерминированность повтора.
// Эталон — готовая редукция thrust::reduce (CCCL из CUDA Toolkit) на
// устройстве; diff^2 считается на хосте как подготовка данных, сама
// редукция — библиотека. Второй эталон — хост-сумма в double (контекст
// допуска). Сумма состоит из неотрицательных квадратов: вырождений нет,
// относительный допуск осмыслен.
// Сборка и запуск: tests/run_tests.sh (из works/Miryz21/lab4).

#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "net.cuh"

namespace {

constexpr int kMaxN = 4097;  // максимальный размер кейса
constexpr double kRelTol = 1e-5;  // относительный допуск против эталонов

int failures = 0;

// Данные кейса: random — равномерные [-3, 3] от mt19937(seed);
// иначе детерминированный паттерн sin(x)/cos(x), x = 0.7*i - 1.3.
void FillData(int n, bool random, std::uint32_t seed, std::vector<float> &pred,
              std::vector<float> &y) {
  pred.resize(static_cast<size_t>(n));
  y.resize(static_cast<size_t>(n));
  if (random) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int i = 0; i < n; ++i) {
      pred[i] = dist(gen);
      y[i] = dist(gen);
    }
    return;
  }
  for (int i = 0; i < n; ++i) {
    const float x = 0.7f * i - 1.3f;
    pred[i] = std::sin(x);
    y[i] = std::cos(x);
  }
}

// Эталон 1: thrust::reduce на устройстве (накопление float).
double RefThrust(const std::vector<float> &diff2) {
  thrust::device_vector<float> d_diff2(diff2.begin(), diff2.end());
  const float sum = thrust::reduce(d_diff2.begin(), d_diff2.end(), 0.0f);
  return sum;
}

// Эталон 2: хост-сумма в double.
double RefDouble(const std::vector<float> &diff2) {
  double acc = 0.0;
  for (float v : diff2) {
    acc += v;
  }
  return acc;
}

// cudaMemcpy с подсчётом неудачи: макросы common.cuh лишь возвращаются из
// функции, а тесту нужно ещё увеличивать счётчик failures — иначе ошибка
// копирования прошла бы как PASS.
bool CopyChecked(void *dst, const void *src, size_t bytes,
                 cudaMemcpyKind kind) {
  if (const cudaError_t err = cudaMemcpy(dst, src, bytes, kind);
      err != cudaSuccess) {
    std::cerr << "CUDA ошибка: " << cudaGetErrorString(err) << "\n";
    return false;
  }
  return true;
}

// Один кейс: заполнить буферы, вызвать Loss, сравнить среднее с эталонами.
// Возвращает loss с GPU (для проверки детерминированности) или NaN при ошибке.
float RunCase(const char *name, int n, bool random, Network &net,
              DeviceBuffer &d_y, DeviceBuffer &d_loss, std::uint32_t seed) {
  std::vector<float> pred, y, diff2;
  FillData(n, random, seed, pred, y);
  diff2.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const float d = pred[i] - y[i];
    diff2[static_cast<size_t>(i)] = d * d;
  }

  if (!CopyChecked(net.pred.Get(), pred.data(), n * sizeof(float),
                   cudaMemcpyHostToDevice) ||
      !CopyChecked(d_y.Get(), y.data(), n * sizeof(float),
                   cudaMemcpyHostToDevice)) {
    ++failures;
    std::printf("%-38s n=%4d  FAIL: копия входа\n", name, n);
    return std::nan("");
  }
  const Batch batch{nullptr, d_y.Get(), n};
  if (Loss(net, batch, d_loss.Get()) != 0) {
    ++failures;
    std::printf("%-38s n=%4d  FAIL: ошибка Loss\n", name, n);
    return std::nan("");
  }
  float gpu = 0.0f;
  if (!CopyChecked(&gpu, d_loss.Get(), sizeof(float), cudaMemcpyDeviceToHost)) {
    ++failures;
    std::printf("%-38s n=%4d  FAIL: копия результата\n", name, n);
    return std::nan("");
  }

  const double ref_thrust = RefThrust(diff2) / n;
  const double ref_double = RefDouble(diff2) / n;
  const double den = std::max(std::abs(ref_double), 1e-9);
  const double err_thrust = std::abs(gpu - ref_thrust) / den;
  const double err_double = std::abs(gpu - ref_double) / den;
  const bool ok = err_thrust <= kRelTol && err_double <= kRelTol;
  if (!ok) {
    ++failures;
  }
  std::printf("%-38s n=%4d  gpu=%.6f  rel_err: thrust=%.2e double=%.2e  %s\n",
              name, n, static_cast<double>(gpu), err_thrust, err_double,
              ok ? "PASS" : "FAIL");
  return gpu;
}

}  // namespace

int main() {
  Network net;
  if (Init(net, kMaxN) != 0) {
    return 1;
  }
  DeviceBuffer d_y(kMaxN), d_loss(1);

  std::printf("Reduce средней MSE (MseKernel через Loss) против эталонов:\n");
  RunCase("один элемент", 1, false, net, d_y, d_loss, 42);
  RunCase("неполный блок (меньше варпа)", 7, false, net, d_y, d_loss, 42);
  RunCase("неполный блок", 100, false, net, d_y, d_loss, 42);
  RunCase("под блоком на 1", kThreads - 1, false, net, d_y, d_loss, 42);
  RunCase("ровно блок", kThreads, false, net, d_y, d_loss, 42);
  RunCase("данные больше блока: +1", kThreads + 1, false, net, d_y, d_loss, 42);
  RunCase("данные больше блока", 1000, false, net, d_y, d_loss, 42);
  RunCase("данные больше блока, простое n", 4097, false, net, d_y, d_loss, 42);
  RunCase("случайные данные", 999, true, net, d_y, d_loss, 7);
  RunCase("случайные + больше блока", 4097, true, net, d_y, d_loss, 7);

  // Детерминированность: повтор того же входа — бит-в-бит тот же результат.
  const float det1 = RunCase("детерминированность: запуск 1", 1000, false, net,
                             d_y, d_loss, 42);
  const float det2 = RunCase("детерминированность: запуск 2", 1000, false, net,
                             d_y, d_loss, 42);
  if (!(det1 == det2)) {
    ++failures;
    std::printf("детерминированность: результаты РАЗЛИЧАЮТСЯ\n");
  } else {
    std::printf("детерминированность: побитово идентично\n");
  }

  std::printf(failures == 0 ? "\nВСЕ ТЕСТЫ PASSED\n" : "\nЕСТЬ FAIL: %d\n",
              failures);
  return failures == 0 ? 0 : 1;
}
