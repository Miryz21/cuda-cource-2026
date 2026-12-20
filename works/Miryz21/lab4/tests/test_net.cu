// Lab 4: численный тест net.cu — GPU против CPU-эталона: forward, loss,
// backward (конечные разности), шаг SGD. Сборка и запуск: tests/run_tests.sh
// (из works/Miryz21/lab4).

#include <cmath>
#include <cstdio>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "net.cuh"

namespace {

constexpr int kCapacity = 8;    // полный батч теста
constexpr int kTailSize = 3;    // хвостовой батч
constexpr int kTailOffset = 5;  // начало хвостового батча
constexpr float kPi = 3.14159265358979f;
constexpr double kFdStep = 1e-3;  // шаг конечных разностей
constexpr double kTolFd = 1e-3;  // допуск сравнения с конечными разностями
constexpr double kTolFwd = 1e-5;  // допуск сравнения forward/loss

// Смещения сегментов параметров (тот же порядок, что в SgdKernel):
// w1[0..15], b1[16..31], w2[32..47], b2[48].
constexpr int kOffB1 = kInputDim * kHiddenDim;            // 16
constexpr int kOffW2 = kOffB1 + kHiddenDim;               // 32
constexpr int kOffB2 = kOffW2 + kHiddenDim * kOutputDim;  // 48

int failures = 0;

void Report(const char *name, double max_err, double tol) {
  const bool ok = max_err <= tol;
  if (!ok) {
    ++failures;
  }
  std::printf("%-32s max_err=%.3e  tol=%.0e  %s\n", name, max_err, tol,
              ok ? "PASS" : "FAIL");
}

// Эталон CPU: forward-проход; результат — pred (double: точные конечные
// разности не требуют отдельной реализации).
std::vector<double> CpuForward(const std::vector<float> &params,
                               const std::vector<float> &x, int n) {
  std::vector<double> pred(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double acc = params[kOffB2];
    for (int j = 0; j < kHiddenDim; ++j) {
      const double pre = params[j] * x[i] + params[kOffB1 + j];
      acc += params[kOffW2 + j] * std::tanh(pre);
    }
    pred[i] = acc;
  }
  return pred;
}

// Эталон CPU: средняя MSE по батчу.
double CpuLoss(const std::vector<double> &pred, const std::vector<float> &y,
               int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    const double diff = pred[i] - y[i];
    acc += diff * diff;
  }
  return acc / n;
}

// Конечные разности: производная лосса по параметру idx (центральная схема).
double CpuFdGrad(const std::vector<float> &params, const std::vector<float> &x,
                 const std::vector<float> &y, int idx) {
  auto loss_at = [&](double delta) {
    std::vector<float> p = params;
    p[idx] += static_cast<float>(delta);
    const std::vector<double> pred =
        CpuForward(p, x, static_cast<int>(x.size()));
    return CpuLoss(pred, y, static_cast<int>(y.size()));
  };
  return (loss_at(kFdStep) - loss_at(-kFdStep)) / (2.0 * kFdStep);
}

// Снять параметры сети на хост (порядок сегментов: w1, b1, w2, b2).
void DownloadParams(const Network &net, std::vector<float> &out) {
  out.assign(kParamCount, 0.0f);
  CUDA_CHECK_VOID(cudaMemcpy(out.data(), net.hidden.w.Get(),
                             kInputDim * kHiddenDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + kOffB1, net.hidden.b.Get(),
                             kHiddenDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + kOffW2, net.out.w.Get(),
                             kHiddenDim * kOutputDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + kOffB2, net.out.b.Get(),
                             kOutputDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
}

// Снять градиенты сети на хост (тот же порядок сегментов).
void DownloadGrads(const Network &net, std::vector<float> &out) {
  out.assign(kParamCount, 0.0f);
  CUDA_CHECK_VOID(cudaMemcpy(out.data(), net.grad_hidden.w.Get(),
                             kInputDim * kHiddenDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + kOffB1, net.grad_hidden.b.Get(),
                             kHiddenDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + kOffW2, net.grad_out.w.Get(),
                             kHiddenDim * kOutputDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + kOffB2, net.grad_out.b.Get(),
                             kOutputDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
}

// Считать pred с GPU на хост.
void DownloadPred(const Network &net, std::vector<float> &out, int n) {
  out.assign(n, 0.0f);
  CUDA_CHECK_VOID(cudaMemcpy(out.data(), net.pred.Get(), n * sizeof(float),
                             cudaMemcpyDeviceToHost));
}

// Машинно-читаемый дамп сценария для внешнего эталона
// (tests/test_torch_ref.py): «DUMP <tag> v0 v1 ...». Формат %.9e — 9
// значащих цифр достаточно для точного round-trip float32.
void Dump(const char *tag, const std::vector<float> &v) {
  std::printf("DUMP %s", tag);
  for (float f : v) {
    std::printf(" %.9e", f);
  }
  std::printf("\n");
}

}  // namespace

int main() {
  // Данные: sin на [-pi, pi], kCapacity точек.
  std::vector<float> xs(kCapacity), ys(kCapacity);
  for (int i = 0; i < kCapacity; ++i) {
    xs[i] = -kPi + 2.0f * kPi * i / (kCapacity - 1);
    ys[i] = std::sin(xs[i]);
  }

  DeviceBuffer dx(kCapacity), dy(kCapacity);
  CUDA_CHECK(cudaMemcpy(dx.Get(), xs.data(), kCapacity * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dy.Get(), ys.data(), kCapacity * sizeof(float),
                        cudaMemcpyHostToDevice));

  Network net;
  if (Init(net, kCapacity) != 0) {
    return 1;
  }
  if (InitRandomWeights(net, kDefaultSeed) != 0) {
    return 1;
  }

  std::vector<float> params;
  DownloadParams(net, params);

  // Тест 1: Forward полного батча (n = kCapacity) против CPU.
  const Batch full{dx.Get(), dy.Get(), kCapacity};
  if (Forward(net, full) != 0) {
    return 1;
  }
  std::vector<float> gpu_pred;
  DownloadPred(net, gpu_pred, kCapacity);
  const std::vector<double> cpu_pred = CpuForward(params, xs, kCapacity);
  double err = 0.0;
  for (int i = 0; i < kCapacity; ++i) {
    err = std::max(err, std::abs(gpu_pred[i] - cpu_pred[i]));
  }
  Report("1. Forward n=8", err, kTolFwd);

  // Тест 2: хвостовой батч (n=3, offset=5). Совпадение первых kTailSize
  // элементов и НЕИЗМЕННЕННОСТЬ pred[kTailSize..kCapacity) — граница.
  const std::vector<float> pred_before = gpu_pred;
  const Batch tail{dx.Get() + kTailOffset, dy.Get() + kTailOffset, kTailSize};
  if (Forward(net, tail) != 0) {
    return 1;
  }
  DownloadPred(net, gpu_pred, kCapacity);
  const std::vector<float> tail_xs(xs.begin() + kTailOffset, xs.end());
  const std::vector<double> tail_pred = CpuForward(params, tail_xs, kTailSize);
  err = 0.0;
  for (int i = 0; i < kTailSize; ++i) {
    err = std::max(err, std::abs(gpu_pred[i] - tail_pred[i]));
  }
  for (int i = kTailSize; i < kCapacity; ++i) {
    err = std::max(err,
                   std::abs(static_cast<double>(gpu_pred[i] - pred_before[i])));
  }
  Report("2. Хвост n=3 offset=5 + граница", err, kTolFwd);

  // Тест 3: Loss полного батча против CPU.
  if (Forward(net, full) != 0) {
    return 1;
  }
  DeviceBuffer d_loss(1);
  if (Loss(net, full, d_loss.Get()) != 0) {
    return 1;
  }
  float gpu_loss = 0.0f;
  CUDA_CHECK(cudaMemcpy(&gpu_loss, d_loss.Get(), sizeof(float),
                        cudaMemcpyDeviceToHost));
  const double cpu_loss = CpuLoss(cpu_pred, ys, kCapacity);
  Report("3. Loss (средняя MSE)", std::abs(gpu_loss - cpu_loss), kTolFwd);
  std::printf("    loss gpu=%.6f cpu=%.6f\n", gpu_loss, cpu_loss);

  // Тест 4: Backward — все 49 градиентов против конечных разностей.
  if (Backward(net, full) != 0) {
    return 1;
  }
  std::vector<float> grads;
  DownloadGrads(net, grads);
  std::vector<double> fd(kParamCount);
  for (int idx = 0; idx < kParamCount; ++idx) {
    fd[idx] = CpuFdGrad(params, xs, ys, idx);
  }
  double max_abs_grad = 0.0;
  err = 0.0;
  for (int idx = 0; idx < kParamCount; ++idx) {
    err = std::max(err, std::abs(fd[idx] - grads[idx]));
    max_abs_grad =
        std::max(max_abs_grad, std::abs(static_cast<double>(grads[idx])));
  }
  Report("4. Backward vs конечные разности", err, kTolFd);
  std::printf("    max|grad|=%.3f (должен быть > 0)\n", max_abs_grad);
  if (max_abs_grad <= 0.0) {
    std::printf("    FAIL: все градиенты нулевые\n");
    ++failures;
  }

  // Тест 5: SgdStep — обновление против CPU (params - lr*fd) и уменьшение
  // лосса после шага.
  constexpr float kLr = 0.05f;
  if (SgdStep(net, kLr) != 0) {
    return 1;
  }
  std::vector<float> new_params;
  DownloadParams(net, new_params);
  err = 0.0;
  for (int idx = 0; idx < kParamCount; ++idx) {
    const double expected = params[idx] - kLr * fd[idx];
    err = std::max(err, std::abs(new_params[idx] - expected));
  }
  Report("5. SgdStep vs CPU", err, 1e-4);
  if (Forward(net, full) != 0 || Loss(net, full, d_loss.Get()) != 0) {
    return 1;
  }
  float new_loss = 0.0f;
  CUDA_CHECK(cudaMemcpy(&new_loss, d_loss.Get(), sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::printf("    loss до шага=%.6f после шага=%.6f (%s)\n", gpu_loss,
              new_loss, new_loss < gpu_loss ? "уменьшился" : "НЕ УМЕНЬШИЛСЯ");
  if (!(new_loss < gpu_loss)) {
    ++failures;
  }

  // Дамп сценария для torch-эталона (lab4.md, строка 27): входы, начальные
  // веса, pred полного батча (тест 1), loss, градиенты, веса после шага.
  Dump("x", xs);
  Dump("y", ys);
  Dump("params", params);
  Dump("pred", pred_before);
  Dump("loss", {gpu_loss});
  Dump("grads", grads);
  Dump("params_after", new_params);
  Dump("lr", {kLr});

  std::printf(failures == 0 ? "\nВСЕ ТЕСТЫ PASSED\n" : "\nЕСТЬ FAIL: %d\n",
              failures);
  return failures == 0 ? 0 : 1;
}
