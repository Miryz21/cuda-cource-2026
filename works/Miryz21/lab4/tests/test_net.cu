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

constexpr int capacity = 8;     // полный батч теста
constexpr int tail_size = 3;    // хвостовой батч
constexpr int tail_offset = 5;  // начало хвостового батча
constexpr float pi = 3.14159265358979f;
constexpr double fd_step = 1e-3;  // шаг конечных разностей
constexpr double tol_fd = 1e-3;  // допуск сравнения с конечными разностями
constexpr double tol_fwd = 1e-5;  // допуск сравнения forward/loss
constexpr float lr = 0.05f;       // шаг SGD для теста 5

// Смещения сегментов параметров (тот же порядок, что в SgdKernel):
// w1[0..15], b1[16..31], w2[32..47], b2[48].
constexpr int off_b1 = input_dim * hidden_dim;            // 16
constexpr int off_w2 = off_b1 + hidden_dim;               // 32
constexpr int off_b2 = off_w2 + hidden_dim * output_dim;  // 48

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
    double acc = params[off_b2];
    for (int j = 0; j < hidden_dim; ++j) {
      const double pre = params[j] * x[i] + params[off_b1 + j];
      acc += params[off_w2 + j] * std::tanh(pre);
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
  return (loss_at(fd_step) - loss_at(-fd_step)) / (2.0 * fd_step);
}

// Снять параметры сети на хост (порядок сегментов: w1, b1, w2, b2).
void DownloadParams(const Network &net, std::vector<float> &out) {
  out.assign(param_count, 0.0f);
  CUDA_CHECK_VOID(cudaMemcpy(out.data(), net.hidden.w.Get(),
                             input_dim * hidden_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + off_b1, net.hidden.b.Get(),
                             hidden_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + off_w2, net.out.w.Get(),
                             hidden_dim * output_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + off_b2, net.out.b.Get(),
                             output_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
}

// Снять градиенты сети на хост (тот же порядок сегментов).
void DownloadGrads(const Network &net, std::vector<float> &out) {
  out.assign(param_count, 0.0f);
  CUDA_CHECK_VOID(cudaMemcpy(out.data(), net.grad_hidden.w.Get(),
                             input_dim * hidden_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + off_b1, net.grad_hidden.b.Get(),
                             hidden_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + off_w2, net.grad_out.w.Get(),
                             hidden_dim * output_dim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(out.data() + off_b2, net.grad_out.b.Get(),
                             output_dim * sizeof(float),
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

// Общее состояние тестов: данные, сеть и промежуточные результаты —
// предсказания полного батча, градиенты конечных разностей, веса после шага.
struct TestContext {
  std::vector<float> xs;
  std::vector<float> ys;
  DeviceBuffer dx;
  DeviceBuffer dy;
  Network net;
  std::vector<float> params;  // начальные веса
  std::vector<float> pred_before;  // предсказания полного батча (тест 1)
  std::vector<double> fd;  // градиенты конечными разностями (тест 4)
  std::vector<float> grads;       // градиенты GPU
  std::vector<float> new_params;  // веса после шага SGD
  float gpu_loss = 0.0f;          // лосс до шага SGD
};

// Тест 1: Forward полного батча (n = capacity) против CPU-эталона.
int TestForwardFullBatch(TestContext &ctx) {
  const Batch full{ctx.dx.Get(), ctx.dy.Get(), capacity};
  if (Forward(ctx.net, full) != 0) {
    return 1;
  }
  std::vector<float> gpu_pred;
  DownloadPred(ctx.net, gpu_pred, capacity);
  const std::vector<double> cpu_pred = CpuForward(ctx.params, ctx.xs, capacity);
  double err = 0.0;
  for (int i = 0; i < capacity; ++i) {
    err = std::max(err, std::abs(gpu_pred[i] - cpu_pred[i]));
  }
  Report("1. Forward n=8", err, tol_fwd);
  ctx.pred_before = gpu_pred;
  return 0;
}

// Тест 2: хвостовой батч (n=3, offset=5): совпадение первых tail_size
// элементов с CPU-эталоном и НЕИЗМЕННЕННОСТЬ pred[tail_size..capacity).
int TestTailBatch(TestContext &ctx) {
  const std::vector<float> pred_before = ctx.pred_before;
  const Batch tail{ctx.dx.Get() + tail_offset, ctx.dy.Get() + tail_offset,
                   tail_size};
  if (Forward(ctx.net, tail) != 0) {
    return 1;
  }
  std::vector<float> gpu_pred;
  DownloadPred(ctx.net, gpu_pred, capacity);
  const std::vector<float> tail_xs(ctx.xs.begin() + tail_offset, ctx.xs.end());
  const std::vector<double> tail_pred =
      CpuForward(ctx.params, tail_xs, tail_size);
  double err = 0.0;
  for (int i = 0; i < tail_size; ++i) {
    err = std::max(err, std::abs(gpu_pred[i] - tail_pred[i]));
  }
  for (int i = tail_size; i < capacity; ++i) {
    err = std::max(err,
                   std::abs(static_cast<double>(gpu_pred[i] - pred_before[i])));
  }
  Report("2. Хвост n=3 offset=5 + граница", err, tol_fwd);
  return 0;
}

// Тест 3: Loss полного батча против CPU-эталона.
int TestLossBatch(TestContext &ctx) {
  const Batch full{ctx.dx.Get(), ctx.dy.Get(), capacity};
  if (Forward(ctx.net, full) != 0) {
    return 1;
  }
  DeviceBuffer d_loss(1);
  if (Loss(ctx.net, full, d_loss.Get()) != 0) {
    return 1;
  }
  CUDA_CHECK(cudaMemcpy(&ctx.gpu_loss, d_loss.Get(), sizeof(float),
                        cudaMemcpyDeviceToHost));
  const std::vector<double> cpu_pred = CpuForward(ctx.params, ctx.xs, capacity);
  const double cpu_loss = CpuLoss(cpu_pred, ctx.ys, capacity);
  Report("3. Loss (средняя MSE)", std::abs(ctx.gpu_loss - cpu_loss), tol_fwd);
  std::printf("    loss gpu=%.6f cpu=%.6f\n", ctx.gpu_loss, cpu_loss);
  return 0;
}

// Тест 4: Backward — все 49 градиентов против конечных разностей;
// контроль ненулевого скрытого градиента (lab4.md, строка 27).
int TestBackward(TestContext &ctx) {
  const Batch full{ctx.dx.Get(), ctx.dy.Get(), capacity};
  if (Backward(ctx.net, full) != 0) {
    return 1;
  }
  DownloadGrads(ctx.net, ctx.grads);
  ctx.fd.assign(param_count, 0.0);
  for (int idx = 0; idx < param_count; ++idx) {
    ctx.fd[idx] = CpuFdGrad(ctx.params, ctx.xs, ctx.ys, idx);
  }
  double max_abs_grad = 0.0;
  double err = 0.0;
  for (int idx = 0; idx < param_count; ++idx) {
    err = std::max(err, std::abs(ctx.fd[idx] - ctx.grads[idx]));
    max_abs_grad =
        std::max(max_abs_grad, std::abs(static_cast<double>(ctx.grads[idx])));
  }
  Report("4. Backward vs конечные разности", err, tol_fd);
  std::printf("    max|grad|=%.3f (должен быть > 0)\n", max_abs_grad);
  if (max_abs_grad <= 0.0) {
    std::printf("    FAIL: все градиенты нулевые\n");
    ++failures;
  }
  return 0;
}

// Тест 5: SgdStep — обновление против CPU (params - lr*fd) и уменьшение
// лосса после шага.
int TestSgdStep(TestContext &ctx) {
  const Batch full{ctx.dx.Get(), ctx.dy.Get(), capacity};
  if (SgdStep(ctx.net, lr) != 0) {
    return 1;
  }
  DownloadParams(ctx.net, ctx.new_params);
  double err = 0.0;
  for (int idx = 0; idx < param_count; ++idx) {
    const double expected = ctx.params[idx] - lr * ctx.fd[idx];
    err = std::max(err, std::abs(ctx.new_params[idx] - expected));
  }
  Report("5. SgdStep vs CPU", err, 1e-4);
  DeviceBuffer d_loss(1);
  if (Forward(ctx.net, full) != 0 || Loss(ctx.net, full, d_loss.Get()) != 0) {
    return 1;
  }
  float new_loss = 0.0f;
  CUDA_CHECK(cudaMemcpy(&new_loss, d_loss.Get(), sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::printf("    loss до шага=%.6f после шага=%.6f (%s)\n", ctx.gpu_loss,
              new_loss,
              new_loss < ctx.gpu_loss ? "уменьшился" : "НЕ УМЕНЬШИЛСЯ");
  if (!(new_loss < ctx.gpu_loss)) {
    ++failures;
  }
  return 0;
}

// Дамп сценария для torch-эталона (lab4.md, строка 27): входы, начальные
// веса, pred полного батча (тест 1), loss, градиенты, веса после шага.
void DumpScenario(const TestContext &ctx) {
  Dump("x", ctx.xs);
  Dump("y", ctx.ys);
  Dump("params", ctx.params);
  Dump("pred", ctx.pred_before);
  Dump("loss", {ctx.gpu_loss});
  Dump("grads", ctx.grads);
  Dump("params_after", ctx.new_params);
  Dump("lr", {lr});
}

}  // namespace

int main() {
  // Данные: sin на [-pi, pi], capacity точек.
  TestContext ctx;
  ctx.xs.resize(capacity);
  ctx.ys.resize(capacity);
  for (int i = 0; i < capacity; ++i) {
    ctx.xs[i] = -pi + 2.0f * pi * i / (capacity - 1);
    ctx.ys[i] = std::sin(ctx.xs[i]);
  }
  ctx.dx = DeviceBuffer(capacity);
  ctx.dy = DeviceBuffer(capacity);
  CUDA_CHECK(cudaMemcpy(ctx.dx.Get(), ctx.xs.data(), capacity * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ctx.dy.Get(), ctx.ys.data(), capacity * sizeof(float),
                        cudaMemcpyHostToDevice));
  if (Init(ctx.net, capacity) != 0 ||
      InitRandomWeights(ctx.net, default_seed) != 0) {
    return 1;
  }
  DownloadParams(ctx.net, ctx.params);

  // Тесты идут по порядку: каждый следующий использует результаты
  // предыдущих (граница хвоста, градиенты конечных разностей, лосс).
  if (TestForwardFullBatch(ctx) != 0 || TestTailBatch(ctx) != 0 ||
      TestLossBatch(ctx) != 0 || TestBackward(ctx) != 0 ||
      TestSgdStep(ctx) != 0) {
    return 1;
  }
  DumpScenario(ctx);

  std::printf(failures == 0 ? "\nВСЕ ТЕСТЫ PASSED\n" : "\nЕСТЬ FAIL: %d\n",
              failures);
  return failures == 0 ? 0 : 1;
}
