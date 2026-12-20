// Lab 4: сеть 1->16->1 — инициализация, handles библиотек и стартовые веса.

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "config.h"
#include "net.cuh"

// cuDNN возвращает свой тип статуса, не cudaError_t — CUDA_CHECK
// для него не подходит. Тот же паттерн, другой тип и строка ошибки.
// Возврат захардкожен в 1: все функции net.cu возвращают int 0/1.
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
  const int hidden_weights = input_dim * hidden_dim;  // скрытый слой: 1*16
  const int out_weights = hidden_dim * output_dim;  // выходной слой: 16*1
  const int hidden_matrix = capacity * hidden_dim;  // матрицы скрытого слоя

  // Веса и градиенты той же формы (Params = пара w+b).
  net.hidden = Params{DeviceBuffer(hidden_weights), DeviceBuffer(hidden_dim)};
  net.grad_hidden =
      Params{DeviceBuffer(hidden_weights), DeviceBuffer(hidden_dim)};
  net.out = Params{DeviceBuffer(out_weights), DeviceBuffer(output_dim)};
  net.grad_out = Params{DeviceBuffer(out_weights), DeviceBuffer(output_dim)};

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
}

int Init(Network &net, int capacity) {
  AllocBuffers(net, capacity);

  // Handles и дескрипторы библиотек: создаются один раз, живут до ~Network.
  CUDNN_CHECK(cudnnCreate(&net.cudnn));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&net.act));
  // Коэффициент активации нужен только ReLU-режимам; у нас tanh — 0.0.
  CUDNN_CHECK(cudnnSetActivationDescriptor(net.act, CUDNN_ACTIVATION_TANH,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&net.tensor));
  // Начальная форма (N, 16, 1, 1); N перезадаётся в Forward/Backward
  // под фактический размер батча (хвостовой батч короче).
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(net.tensor, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, capacity, hidden_dim,
                                         1, 1));
  return 0;
}

int InitRandomWeights(Network &net, std::uint32_t seed) {
  // Xavier: std = sqrt(2/(fan_in+fan_out)); для 1->16 и 16->1 обоих
  // sqrt(2/17) — сеть симметрична. mt19937 на хосте: детерминирован по seed.
  const float std_w = std::sqrt(2.0f / (input_dim + hidden_dim));
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, std_w);

  std::vector<float> w1(input_dim * hidden_dim);
  std::vector<float> w2(hidden_dim * output_dim);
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
  CUDA_CHECK(cudaMemset(net.hidden.b.Get(), 0, hidden_dim * sizeof(float)));
  CUDA_CHECK(cudaMemset(net.out.b.Get(), 0, output_dim * sizeof(float)));
  return 0;
}
namespace {

// Map: скрытый слой целиком: pre[16*i+j] = w1[j]*x[i] + b1[j].
// Matmul и bias одним запуском (вместо sgemm + AddBiasKernel).
// Поток на элемент: idx = 16*i + j — та же раскладка, что у pre.
__global__ void PreKernel(float *pre, const float *x, const float *w1,
                          const float *b1, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n * hidden_dim) {
    const int i = idx / hidden_dim;
    const int j = idx % hidden_dim;
    pre[idx] = w1[j] * x[i] + b1[j];
  }
}

// Map+Reduce: выходной слой целиком:
// pred[i] = sum_j w2[j]*h[16*i+j] + b2. Поток на пример;
// сумма по 16 скрытым нейронам последовательная — детерминированный
// порядок (вместо sgemm + AddBiasKernel).
__global__ void PredKernel(float *pred, const float *h, const float *w2,
                           const float *b2, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = b2[0];
    for (int j = 0; j < hidden_dim; ++j) {
      acc += w2[j] * h[i * hidden_dim + j];
    }
    pred[i] = acc;
  }
}

}  // namespace

int Forward(const Network &net, const Batch &batch) {
  const int n = batch.size;
  const float alpha = 1.0f;  // масштаб произведения
  const float beta = 0.0f;  // beta = 0: результат перезаписывается

  // Скрытый слой: matmul и bias одним запуском.
  const int pre_blocks = (n * hidden_dim + threads - 1) / threads;
  PreKernel<<<pre_blocks, threads>>>(net.pre.Get(), batch.x, net.hidden.w.Get(),
                                     net.hidden.b.Get(), n);

  // h = tanh(pre) — legacy API cuDNN. Число строк N дескриптора
  // перезадаётся: хвостовой батч короче capacity.
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      net.tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, hidden_dim, 1, 1));
  CUDNN_CHECK(cudnnActivationForward(net.cudnn, net.act, &alpha, net.tensor,
                                     net.pre.Get(), &beta, net.tensor,
                                     net.h.Get()));

  // Выходной слой: matmul и bias одним запуском.
  const int pred_blocks = (n + threads - 1) / threads;
  PredKernel<<<pred_blocks, threads>>>(net.pred.Get(), net.h.Get(),
                                       net.out.w.Get(), net.out.b.Get(), n);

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
  if (i < n * hidden_dim) {
    dh[i] = dy[i / hidden_dim] * w2[i % hidden_dim];
  }
}

// Reduce: градиенты выходного слоя одним запуском:
// gw2[j] = sum_i dy[i]*h[16*i+j] и gb2 = sum_i dy[i].
// Потоки 0..15 — по весу на каждый; 17-й поток — bias выхода
// (вместо sgemm + SumColumnsKernel).
__global__ void OutGradKernel(float *gw2, float *gb2, const float *h,
                              const float *dy, int n) {
  const int j = threadIdx.x;
  if (j < hidden_dim) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
      acc += dy[i] * h[i * hidden_dim + j];
    }
    gw2[j] = acc;
  } else if (j == hidden_dim) {  // bias выхода: одно значение
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
      acc += dy[i];
    }
    gb2[0] = acc;
  }
}

// Reduce: градиенты скрытого слоя одним запуском:
// gw1[j] = sum_i x[i]*dpre[16*i+j] и gb1[j] = sum_i dpre[16*i+j].
// Поток на j: один проход по батчу заполняет обе суммы — dpre
// читается один раз на элемент (вместо sgemm + SumColumnsKernel).
__global__ void HiddenGradKernel(float *gw1, float *gb1, const float *dpre,
                                 const float *x, int n) {
  const int j = threadIdx.x;
  if (j < hidden_dim) {
    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (int i = 0; i < n; ++i) {
      const float d = dpre[i * hidden_dim + j];
      acc_w += x[i] * d;
      acc_b += d;
    }
    gw1[j] = acc_w;
    gb1[j] = acc_b;
  }
}

// Reduce MSE одним блоком: потоки копят свои элементы с шагом blockDim.x,
// затем дерево по shared memory; поток 0 делит на n (среднее по батчу).
__global__ void MseKernel(float *d_loss, const float *pred, const float *y,
                          int n) {
  __shared__ float tile[threads];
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
  const int off_b1 = input_dim * hidden_dim;            // 16
  const int off_w2 = off_b1 + hidden_dim;               // 32
  const int off_b2 = off_w2 + hidden_dim * output_dim;  // 48
  if (p < off_b1) {
    w1[p] -= lr * g1[p];
  } else if (p < off_w2) {
    b1[p - off_b1] -= lr * g2[p - off_b1];
  } else if (p < off_b2) {
    w2[p - off_w2] -= lr * g3[p - off_w2];
  } else if (p < off_b2 + output_dim) {
    b2[0] -= lr * g4[0];
  }
}

}  // namespace

int Loss(const Network &net, const Batch &batch, float *d_loss) {
  // Предусловие: batch.y != nullptr — Loss вызывается только на обучении.
  MseKernel<<<1, threads>>>(d_loss, net.pred.Get(), batch.y, batch.size);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int Backward(const Network &net, const Batch &batch) {
  const int n = batch.size;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // dy = 2*(pred-y)/n — градиент средней MSE по выходу (Map).
  const int blocks = (n + threads - 1) / threads;
  DyKernel<<<blocks, threads>>>(net.dy.Get(), net.pred.Get(), batch.y, n);

  // Градиенты выходного слоя: gw2 и gb2 одним Reduce-запуском
  // (вместо sgemm + SumColumnsKernel).
  OutGradKernel<<<1, threads>>>(net.grad_out.w.Get(), net.grad_out.b.Get(),
                                net.h.Get(), net.dy.Get(), n);

  // dh[i*16+j] = dy[i]*w2[j] — градиент обратно в скрытый слой (Map).
  const int hidden_blocks = (n * hidden_dim + threads - 1) / threads;
  DhKernel<<<hidden_blocks, threads>>>(net.dh.Get(), net.dy.Get(),
                                       net.out.w.Get(), n);

  // dpre = dh * tanh'(pre) — backward cuDNN. Порядок аргументов отличается
  // от forward: сначала y (h), потом dy (dh), потом x (pre), в конце dx (dpre).
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      net.tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, hidden_dim, 1, 1));
  CUDNN_CHECK(cudnnActivationBackward(net.cudnn, net.act, &alpha, net.tensor,
                                      net.h.Get(), net.tensor, net.dh.Get(),
                                      net.tensor, net.pre.Get(), &beta,
                                      net.tensor, net.dpre.Get()));

  // Градиенты скрытого слоя: gw1 и gb1 одним Reduce-запуском
  // (вместо sgemm + SumColumnsKernel).
  HiddenGradKernel<<<1, threads>>>(net.grad_hidden.w.Get(),
                                   net.grad_hidden.b.Get(), net.dpre.Get(),
                                   batch.x, n);

  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int SgdStep(Network &net, float lr) {
  // Все параметры за один запуск: один блок, потоков ровно столько,
  // сколько параметров (хвостовой варп недогружен — это неважно).
  SgdKernel<<<1, param_count>>>(
      net.hidden.w.Get(), net.hidden.b.Get(), net.out.w.Get(), net.out.b.Get(),
      net.grad_hidden.w.Get(), net.grad_hidden.b.Get(), net.grad_out.w.Get(),
      net.grad_out.b.Get(), lr);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}
