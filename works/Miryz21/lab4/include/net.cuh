// Lab 4: сеть 1->16->1 (tanh в скрытом слое, линейный выход):
// буферы, handles библиотек и функции шага обучения.

#ifndef LAB4_NET_CUH_
#define LAB4_NET_CUH_

#include <cublas_v2.h>
#include <cudnn.h>

#include <cstdint>

#include "common.cuh"
#include "data.cuh"

// Обучаемые параметры слоя: синапсы w и смещения b.
// Ровно их чекпоинт сохраняет и только их трогает InitRandomWeights.
struct Params {
  DeviceBuffer w, b;
};

// MLP 1->16->1. capacity — максимальный размер батча: под него
// аллоцируются промежуточные буферы (capacity x 16 и capacity x 1).
struct Network {
  // Скрытый слой 1->16: w[16], b[16]; выходной слой 16->1: w[16], b[1].
  Params hidden;
  Params out;
  // Градиенты — те же формы, что и параметры: их пишет Backward,
  // их читает SgdStep. В чекпоинт не попадают.
  Params grad_hidden;
  Params grad_out;

  // Промежуточные forward: pre — до tanh, h — после, pred — выход.
  DeviceBuffer pre, h, pred;
  // Промежуточные backward: dy — градиент по pred, dh — по h,
  // dpre — по pre.
  DeviceBuffer dy, dh, dpre;

  // Handles и дескрипторы: создаются в Init, уничтожаются в ~Network.
  cublasHandle_t cublas = nullptr;
  cudnnHandle_t cudnn = nullptr;
  cudnnActivationDescriptor_t act = nullptr;  // режим TANH
  cudnnTensorDescriptor_t tensor = nullptr;   // форма (N, 16, 1, 1)

  ~Network();  // объявлен здесь, определяется в net.cu
};

// Выделяет буферы под capacity, создаёт handles и дескрипторы.
// Веса при этом НЕ инициализированы. Код: 0 — ок, 1 — ошибка.
int Init(Network &net, int capacity);

// Инициализация весов для обучения: Xavier (std = sqrt(2/17)), bias = 0.
// ГСЧ mt19937 на хосте, детерминирована по seed. Код: 0 — ок, 1 — ошибка.
int InitRandomWeights(Network &net, std::uint32_t seed);

// Forward батча: pre = x*w1 + b1; h = tanh(pre) (cuDNN);
// pred = h*w2 + b2 (cuBLAS + Map-ядро для bias). Код: 0 — ок, 1 — ошибка.
int Forward(const Network &net, const Batch &batch);

// MSE батча: свой Reduce-ядро sum((pred - y)^2)/size -> d_loss.
// d_loss — указатель на ОДИН float в device-памяти (буфер у вызывающего).
// Код: 0 — ок, 1 — ошибка.
int Loss(const Network &net, const Batch &batch, float *d_loss);

// Backward батча: заполняет grad_hidden и grad_out. Градиенты согласованы
// со средним по всем выходам батча (dy = 2*(pred-y)/size).
// Код: 0 — ок, 1 — ошибка.
int Backward(const Network &net, const Batch &batch);

// Шаг mini-batch SGD: w -= lr * gw для всех 49 параметров (Map-ядро).
// Код: 0 — ок, 1 — ошибка.
int SgdStep(Network &net, float lr);

#endif  // LAB4_NET_CUH_
