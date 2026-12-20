// Lab 5: структура сети AlexNet-style и её forward/backward.
//
// Веса лежат одним плоским буфером params (сегменты в фиксированном порядке,
// смещения seg_off); градиенты и импульс SGD — такой же длины. Активации
// стадий и свёрток — отдельные device-буферы под текущий батч.

#ifndef LAB5_NET_CUH_
#define LAB5_NET_CUH_

#include <cublas_v2.h>
#include <cudnn.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common.cuh"

// Порядок сегментов в params: веса и смещения свёрток 0..4, затем веса и
// смещения трёх линейных слоёв, gamma/beta LayerNorm.
enum Segment {
  seg_conv1_w = 0,
  seg_conv1_b,
  seg_conv2_w,
  seg_conv2_b,
  seg_conv3_w,
  seg_conv3_b,
  seg_conv4_w,
  seg_conv4_b,
  seg_conv5_w,
  seg_conv5_b,
  seg_lin1_w,
  seg_lin1_b,
  seg_ln_gamma,
  seg_ln_beta,
  seg_lin2_w,
  seg_lin2_b,
  seg_lin3_w,
  seg_lin3_b,
  seg_count
};

struct Network {
  cudnnHandle_t cudnn = nullptr;
  cublasHandle_t blas = nullptr;
  std::size_t batch = 0;  // батч, под который созданы дескрипторы cuDNN
  std::size_t seg_off[seg_count] = {0};

  DeviceBuffer<float> params;
  DeviceBuffer<float> grads;
  DeviceBuffer<float> momentum;
  DeviceBuffer<float> input;  // копия нормализованных входов текущего батча

  DeviceBuffer<float> conv[5];  // выход свёртки i (после bias+ReLU, до pool)
  DeviceBuffer<float> stage[5];  // выход стадии i (после pool или свёртки)
  DeviceBuffer<float> dconv[5];  // градиент по conv[i] (после ReLU-backward)
  DeviceBuffer<float> dstage[5];  // градиент по стадии i
  DeviceBuffer<float> lin1;       // 512: до LayerNorm
  DeviceBuffer<float> lin1n;      // 512: после LayerNorm и ReLU
  DeviceBuffer<float> lin2;       // 256: после ReLU
  DeviceBuffer<float> logits;     // 100 логитов
  DeviceBuffer<float> row_mean;   // batch: среднее LayerNorm
  DeviceBuffer<float> row_rstd;   // batch: 1/sqrt(var + eps)
  DeviceBuffer<float> dlogits;  // 100: градиент loss по логитам
  DeviceBuffer<float> dlin1;  // 512: градиент по lin1 (до LayerNorm)
  DeviceBuffer<float> dlin1n;  // 512: градиент по lin1n
  DeviceBuffer<float> dlin2;   // 256: градиент по lin2

  // Дескрипторы cuDNN под текущий batch; пересоздаются при смене батча.
  cudnnTensorDescriptor_t conv_x[5] = {};
  cudnnTensorDescriptor_t conv_y[5] = {};
  cudnnFilterDescriptor_t conv_w[5] = {};
  cudnnTensorDescriptor_t pool_y[5] = {};
  cudnnConvolutionDescriptor_t conv_desc[5] = {};
  cudnnPoolingDescriptor_t pool_desc[5] = {};
  cudnnConvolutionFwdAlgo_t fwd_algo =
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  cudnnConvolutionBwdFilterAlgo_t bwd_filter_algo =
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  cudnnConvolutionBwdDataAlgo_t bwd_data_algo =
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  std::size_t workspace_bytes = 0;
  DeviceBuffer<char> workspace;
};

// Создаёт буферы и дескрипторы под batch, handles cuDNN/cuBLAS, смещения
// сегментов. Код: 0 — успех, 1 — ошибка CUDA/cuDNN.
int InitNetwork(Network *net, std::size_t batch);

// Освобождает дескрипторы и handles; буферы освободит DeviceBuffer.
void DestroyNetwork(Network *net);

// Пересоздаёт дескрипторы cuDNN под новый batch (буферы под него же).
// Код: 0 — успех, 1 — ошибка.
int ResizeNetwork(Network *net, std::size_t batch);

// Пересоздаёт буферы и дескрипторы, только если batch отличается текущего.
// Код: 0 — успех, 1 — ошибка.
int EnsureBatchSize(Network &net, std::size_t batch);

// Число параметров сети (размер буфера params).
std::size_t NetworkParamCount();

// Записывает веса на хост (для чекпоинта и инициализации).
std::vector<float> CopyParamsToHost(const Network &net);

// Загружает веса с хоста в params.
int CopyParamsFromHost(Network &net, const std::vector<float> &params);

// Forward по всему батчу (net.batch): x — нормализованные входы NCHW
// (device, batch*3*32*32); копируется во внутренний буфер input.
int ForwardNetwork(Network &net, const float *x);

// Backward по батчу: labels — fine-метки (device); заполняет grads всех
// сегментов (loss усреднён по batch) и dlogits.
int BackwardNetwork(Network &net, const int *labels);

// Шаг SGD с импульсом: params += v, v = momentum*v - lr*grads (по элементам).
int SgdMomentumStep(Network &net, float learning_rate, float momentum);

// Инициализация весов: He-normal для весов (fan_in сегмента), нули для
// смещений, gamma=1 и beta=0 для LayerNorm; зерно seed.
int InitRandomWeights(Network &net, std::uint32_t seed);

#endif  // LAB5_NET_CUH_