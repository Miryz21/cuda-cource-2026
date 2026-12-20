// Lab 5: численные тесты собственных операций — LayerNorm и softmax/
// cross-entropy. Все тензоры живут в device-буферах (ядра пишут только туда);
// градиенты сверяются с конечными разностями скалярного функционала, те же
// числа печатаются DUMP-строками для torch-сверки (check_ops_torch.py).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#include "common.cuh"
#include "layernorm.cuh"
#include "softmax_ce.cuh"

namespace {

int failures = 0;
constexpr float eps = 1e-5f;
constexpr float fd_step = 1e-3f;  // шаг центральных разностей
constexpr float fd_tol = 5e-3f;  // допуск FD: шум округления ~|f|*eps/h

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
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::vector<float> plus = values;
    std::vector<float> minus = values;
    plus[i] += fd_step;
    minus[i] -= fd_step;
    const float numeric = (loss(plus) - loss(minus)) / (2.0f * fd_step);
    if (std::fabs(numeric - grad[i]) > fd_tol) {
      FailGradient(name, i, numeric, grad[i]);
    }
  }
  std::printf("PASS: градиент %s против FD\n", name);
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

}  // namespace

int main() {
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