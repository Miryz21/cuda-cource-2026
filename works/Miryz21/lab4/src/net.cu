// Lab 4: сеть 1->16->1 — инициализация, handles библиотек и стартовые веса.

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "config.h"
#include "net.cuh"

// cuBLAS/cuDNN возвращают свои типы статусов, не cudaError_t — CUDA_CHECK
// для них не подходит. Тот же паттерн, другой тип и строка ошибки.
// Возврат захардкожен в 1: все функции net.cu возвращают int 0/1.
#define CUBLAS_CHECK(call)                                               \
  if (const cublasStatus_t st_ = (call); st_ != CUBLAS_STATUS_SUCCESS) { \
    std::cerr << "cuBLAS ошибка: " << cublasGetStatusString(st_)         \
              << " (строка " << __LINE__ << ")\n";                       \
    return 1;                                                            \
  }
#define CUDNN_CHECK(call)                                                          \
  if (const cudnnStatus_t st_ = (call); st_ != CUDNN_STATUS_SUCCESS) {             \
    std::cerr << "cuDNN ошибка: " << cudnnGetErrorString(st_) << " (строка " \
              << __LINE__ << ")\n";                                                \
    return 1;                                                                      \
  }

namespace {

// Выделяет веса/градиенты (пары Params) и промежуточные буферы под
// заданную capacity батча. Ошибку cudaMalloc DeviceBuffer печатает сам
// (common.cuh), поэтому код возврата здесь не требуется.
void AllocBuffers(Network &net, int capacity) {
  // Размеры в float'ах: сколько элементов в буфере такой формы.
  const int hidden_weights = kInputDim * kHiddenDim;  // скрытый слой: 1*16
  const int out_weights = kHiddenDim * kOutputDim;  // выходной слой: 16*1
  const int hidden_matrix = capacity * kHiddenDim;  // матрицы скрытого слоя

  // Веса и градиенты той же формы (Params = пара w+b).
  net.hidden = Params{DeviceBuffer(hidden_weights), DeviceBuffer(kHiddenDim)};
  net.grad_hidden =
      Params{DeviceBuffer(hidden_weights), DeviceBuffer(kHiddenDim)};
  net.out = Params{DeviceBuffer(out_weights), DeviceBuffer(kOutputDim)};
  net.grad_out = Params{DeviceBuffer(out_weights), DeviceBuffer(kOutputDim)};

  // Промежуточные: pre/h/dh/dpre — матрицы скрытого слоя, pred/dy —
  // векторы выхода и его градиента (capacity элементов).
  net.pre = DeviceBuffer(hidden_matrix);
  net.h = DeviceBuffer(hidden_matrix);
  net.dh = DeviceBuffer(hidden_matrix);
  net.dpre = DeviceBuffer(hidden_matrix);
  net.pred = DeviceBuffer(capacity);
  net.dy = DeviceBuffer(capacity);
}

}  // namespace

Network::~Network() {
  // Уничтожаем в обратном порядке создания; статусы игнорируем — деструктор
  // не может вернуть код. nullptr-страховки спасают при частичном Init.
  // Буферы-члены (DeviceBuffer) освободятся своими деструкторами.
  if (tensor != nullptr) {
    cudnnDestroyTensorDescriptor(tensor);
  }
  if (act != nullptr) {
    cudnnDestroyActivationDescriptor(act);
  }
  if (cudnn != nullptr) {
    cudnnDestroy(cudnn);
  }
  if (cublas != nullptr) {
    cublasDestroy(cublas);
  }
}

int Init(Network &net, int capacity) {
  AllocBuffers(net, capacity);

  // Handles и дескрипторы библиотек: создаются один раз, живут до ~Network.
  CUBLAS_CHECK(cublasCreate(&net.cublas));
  CUDNN_CHECK(cudnnCreate(&net.cudnn));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&net.act));
  // Коэффициент активации нужен только ReLU-режимам; у нас tanh — 0.0.
  CUDNN_CHECK(cudnnSetActivationDescriptor(net.act, CUDNN_ACTIVATION_TANH,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&net.tensor));
  // Начальная форма (N, 16, 1, 1); N перезадаётся в Forward/Backward
  // под фактический размер батча (хвостовой батч короче).
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(net.tensor, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, capacity, kHiddenDim,
                                         1, 1));
  return 0;
}

int InitRandomWeights(Network &net, std::uint32_t seed) {
  // Xavier: std = sqrt(2/(fan_in+fan_out)); для 1->16 и 16->1 обоих
  // sqrt(2/17) — сеть симметрична. mt19937 на хосте: детерминирован по seed.
  const float std_w = std::sqrt(2.0f / (kInputDim + kHiddenDim));
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, std_w);

  std::vector<float> w1(kInputDim * kHiddenDim);
  std::vector<float> w2(kHiddenDim * kOutputDim);
  for (float &v : w1) {
    v = dist(gen);
  }
  for (float &v : w2) {
    v = dist(gen);
  }

  CUDA_CHECK(cudaMemcpy(net.hidden.w.Get(), w1.data(),
                        w1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(net.out.w.Get(), w2.data(), w2.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  // Bias = 0: симметрию уже ломают случайные веса.
  CUDA_CHECK(cudaMemset(net.hidden.b.Get(), 0, kHiddenDim * sizeof(float)));
  CUDA_CHECK(cudaMemset(net.out.b.Get(), 0, kOutputDim * sizeof(float)));
  return 0;
}
namespace {

// Map: прибавляет к каждому элементу его bias: data[i] += bias[i % count].
// Скрытый слой: count = 16 (у каждого нейрона свой bias);
// выходной: count = 1 (один bias на весь батч).
__global__ void AddBiasKernel(float *data, const float *bias, int n,
                              int bias_count) {  // Map-ядро
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    data[i] += bias[i % bias_count];
  }
}

// Запуск AddBiasKernel: 1D-сетка из 256-поточных блоков (стиль лекций);
// число блоков округляется вверх до целого.
void AddBias(float *data, const float *bias, int n, int bias_count) {
  constexpr int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  AddBiasKernel<<<blocks, threads>>>(data, bias, n, bias_count);
}

}  // namespace

int Forward(const Network &net, const Batch &batch) {
  const int n = batch.size;
  const float alpha = 1.0f;  // масштаб произведения
  const float beta = 0.0f;  // beta = 0: C перезаписывается, не накапливается

  // Слой 1 без bias: pre = x (*) w1 (внешнее произведение).
  // cuBLAS мыслит столбцами: C (16 x n) = A (16 x 1) * B (1 x n);
  // столбец c матрицы C — все 16 скрытых значений примера c (ldc = 16).
  CUBLAS_CHECK(cublasSgemm(net.cublas, CUBLAS_OP_N, CUBLAS_OP_N, kHiddenDim, n,
                           1, &alpha, net.hidden.w.Get(), kHiddenDim, batch.x,
                           1, &beta, net.pre.Get(), kHiddenDim));

  // Bias скрытого слоя: у каждого примера 16 значений, индекс i % 16.
  AddBias(net.pre.Get(), net.hidden.b.Get(), n * kHiddenDim, kHiddenDim);

  // h = tanh(pre) — legacy API cuDNN. Число строк N дескриптора
  // перезадаётся: хвостовой батч короче capacity.
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      net.tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, kHiddenDim, 1, 1));
  CUDNN_CHECK(cudnnActivationForward(net.cudnn, net.act, &alpha, net.tensor,
                                     net.pre.Get(), &beta, net.tensor,
                                     net.h.Get()));

  // Слой 2 без bias: pred = h * w2 (сумма по 16 скрытым значениям).
  // Здесь C — столбец (1 x n): pred[c] = sum_j w2[j] * h[c * 16 + j].
  CUBLAS_CHECK(cublasSgemm(net.cublas, CUBLAS_OP_N, CUBLAS_OP_N, 1, n,
                           kHiddenDim, &alpha, net.out.w.Get(), 1, net.h.Get(),
                           kHiddenDim, &beta, net.pred.Get(), 1));

  // Bias выхода: одно значение на весь батч (bias_count = 1).
  AddBias(net.pred.Get(), net.out.b.Get(), n, kOutputDim);

  // Ошибки запуска ядер (конфигурация или ранние асинхронные) всплывают здесь.
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

namespace {

// Map: градиент средней MSE по выходу: dy[i] = 2*(pred[i]-y[i])/n.
// Деление на n согласует градиенты со средним (строка задания 19).
__global__ void DyKernel(float *dy, const float *pred, const float *y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    dy[i] = 2.0f * (pred[i] - y[i]) / n;
  }
}

// Map: градиент обратно в скрытый слой: dh[i*16+j] = dy[i] * w2[j].
__global__ void DhKernel(float *dh, const float *dy, const float *w2, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * kHiddenDim) {
    dh[i] = dy[i / kHiddenDim] * w2[i % kHiddenDim];
  }
}

// Reduce: сумма столбцов: out[j] = sum_i in[i*cols + j].
// Один поток на столбец; строки суммируются последовательно (батч короток).
__global__ void SumColumnsKernel(float *out, const float *in, int rows,
                                 int cols) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < cols) {
    float acc = 0.0f;
    for (int i = 0; i < rows; ++i) {
      acc += in[i * cols + j];
    }
    out[j] = acc;
  }
}

// Reduce MSE одним блоком: потоки копят свои элементы с шагом blockDim.x,
// затем дерево по shared memory; поток 0 делит на n (среднее по батчу).
__global__ void MseKernel(float *d_loss, const float *pred, const float *y,
                          int n) {
  __shared__ float tile[256];
  const int tid = threadIdx.x;
  float acc = 0.0f;
  for (int i = tid; i < n; i += blockDim.x) {
    const float diff = pred[i] - y[i];
    acc += diff * diff;
  }
  tile[tid] = acc;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      tile[tid] += tile[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_loss[0] = tile[0] / n;
  }
}

// Map: один шаг SGD сразу для всех 49 параметров: w -= lr * gw.
// Сегменты по порядку: hidden.w (16), hidden.b (16), out.w (16), out.b (1).
__global__ void SgdKernel(float *w1, float *b1, float *w2, float *b2,
                          const float *g1, const float *g2, const float *g3,
                          const float *g4, float lr) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int off_b1 = kInputDim * kHiddenDim;            // 16
  const int off_w2 = off_b1 + kHiddenDim;               // 32
  const int off_b2 = off_w2 + kHiddenDim * kOutputDim;  // 48
  if (p < off_b1) {
    w1[p] -= lr * g1[p];
  } else if (p < off_w2) {
    b1[p - off_b1] -= lr * g2[p - off_b1];
  } else if (p < off_b2) {
    w2[p - off_w2] -= lr * g3[p - off_w2];
  } else if (p < off_b2 + kOutputDim) {
    b2[0] -= lr * g4[0];
  }
}

}  // namespace

int Loss(const Network &net, const Batch &batch, float *d_loss) {
  // Предусловие: batch.y != nullptr — Loss вызывается только на обучении.
  MseKernel<<<1, 256>>>(d_loss, net.pred.Get(), batch.y, batch.size);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int Backward(const Network &net, const Batch &batch) {
  const int n = batch.size;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // dy = 2*(pred-y)/n — градиент средней MSE по выходу (Map).
  constexpr int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  DyKernel<<<blocks, threads>>>(net.dy.Get(), net.pred.Get(), batch.y, n);

  // Слой выхода: dW2[j] = sum_i dy[i]*h[i*16+j]. Та же sgemm-раскладка,
  // что и в Forward, но «развёрнутая»: C (16 x 1) = A (16 x n) * B (n x 1),
  // где A = h (столбец c — пример c), B = dy.
  CUBLAS_CHECK(cublasSgemm(net.cublas, CUBLAS_OP_N, CUBLAS_OP_N, kHiddenDim, 1,
                           n, &alpha, net.h.Get(), kHiddenDim, net.dy.Get(), n,
                           &beta, net.grad_out.w.Get(), kHiddenDim));
  // db2 = sum_i dy[i] — сумма одного столбца dy.
  SumColumnsKernel<<<1, threads>>>(net.grad_out.b.Get(), net.dy.Get(), n, 1);

  // dh[i*16+j] = dy[i]*w2[j] — градиент обратно в скрытый слой (Map).
  const int hidden_blocks = (n * kHiddenDim + threads - 1) / threads;
  DhKernel<<<hidden_blocks, threads>>>(net.dh.Get(), net.dy.Get(),
                                       net.out.w.Get(), n);

  // dpre = dh * tanh'(pre) — backward cuDNN. Порядок аргументов отличается
  // от forward: сначала y (h), потом dy (dh), потом x (pre), в конце dx (dpre).
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      net.tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, kHiddenDim, 1, 1));
  CUDNN_CHECK(cudnnActivationBackward(net.cudnn, net.act, &alpha, net.tensor,
                                      net.h.Get(), net.tensor, net.dh.Get(),
                                      net.tensor, net.pre.Get(), &beta,
                                      net.tensor, net.dpre.Get()));

  // Слой скрытый: dW1[j] = sum_i dpre[i*16+j]*x[i] — та же раскладка,
  // что и dW2, только A = dpre и B = x.
  CUBLAS_CHECK(cublasSgemm(net.cublas, CUBLAS_OP_N, CUBLAS_OP_N, kHiddenDim, 1,
                           n, &alpha, net.dpre.Get(), kHiddenDim, batch.x, n,
                           &beta, net.grad_hidden.w.Get(), kHiddenDim));
  // db1[j] = sum_i dpre[i*16+j] — 16 столбцов dpre.
  SumColumnsKernel<<<1, threads>>>(net.grad_hidden.b.Get(), net.dpre.Get(), n,
                                   kHiddenDim);

  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int SgdStep(Network &net, float lr) {
  // Все 49 параметров за один запуск: один блок, потоков ровно столько,
  // сколько параметров (хвостовой варп недогружен — это неважно).
  constexpr int total = kInputDim * kHiddenDim + kHiddenDim +
                        kHiddenDim * kOutputDim + kOutputDim;
  SgdKernel<<<1, total>>>(net.hidden.w.Get(), net.hidden.b.Get(),
                          net.out.w.Get(), net.out.b.Get(),
                          net.grad_hidden.w.Get(), net.grad_hidden.b.Get(),
                          net.grad_out.w.Get(), net.grad_out.b.Get(), lr);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}