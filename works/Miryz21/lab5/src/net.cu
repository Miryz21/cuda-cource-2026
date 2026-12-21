// Lab 5: сборка AlexNet-style сети: cuDNN-свёртки и pooling, cuBLAS для
// линейных слоёв, собственные ядра bias/ReLU/редукций; forward, backward,
// SGD с импульсом.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "config.h"
#include "net.cuh"
#include "ops.cuh"

#define CUDNN_CHECK(call)                                                      \
  if (const cudnnStatus_t status_ = (call); status_ != CUDNN_STATUS_SUCCESS) { \
    std::cerr << "cuDNN ошибка: " << cudnnGetErrorString(status_)              \
              << " (строка " << __LINE__ << ")\n";                             \
    return 1;                                                                  \
  }
#define CUDNN_CHECK_VOID(call)                                                 \
  if (const cudnnStatus_t status_ = (call); status_ != CUDNN_STATUS_SUCCESS) { \
    std::cerr << "cuDNN ошибка: " << cudnnGetErrorString(status_)              \
              << " (строка " << __LINE__ << ")\n";                             \
    return;                                                                    \
  }

namespace {

constexpr int block_threads = 256;

// Размер сегментов params в порядке enum Segment.
constexpr std::size_t seg_size[seg_count] = {
    static_cast<std::size_t>(conv_filters[0]) * conv_in_channels[0] *
        conv_kernel[0] * conv_kernel[0],
    static_cast<std::size_t>(conv_filters[0]),
    static_cast<std::size_t>(conv_filters[1]) * conv_in_channels[1] *
        conv_kernel[1] * conv_kernel[1],
    static_cast<std::size_t>(conv_filters[1]),
    static_cast<std::size_t>(conv_filters[2]) * conv_in_channels[2] *
        conv_kernel[2] * conv_kernel[2],
    static_cast<std::size_t>(conv_filters[2]),
    static_cast<std::size_t>(conv_filters[3]) * conv_in_channels[3] *
        conv_kernel[3] * conv_kernel[3],
    static_cast<std::size_t>(conv_filters[3]),
    static_cast<std::size_t>(conv_filters[4]) * conv_in_channels[4] *
        conv_kernel[4] * conv_kernel[4],
    static_cast<std::size_t>(conv_filters[4]),
    static_cast<std::size_t>(lin1_out) * flatten_dim,
    static_cast<std::size_t>(lin1_out),
    static_cast<std::size_t>(lin1_out),
    static_cast<std::size_t>(lin1_out),
    static_cast<std::size_t>(lin2_out) * lin1_out,
    static_cast<std::size_t>(lin2_out),
    static_cast<std::size_t>(num_classes) * lin2_out,
    static_cast<std::size_t>(num_classes)};

constexpr std::size_t param_total = [] {
  std::size_t sum = 0;
  for (std::size_t i = 0; i < seg_count; ++i) {
    sum += seg_size[i];
  }
  return sum;
}();

// Пространственный размер входа свёртки i: для первой — изображение,
// иначе выход предыдущей стадии.
int InputSize(int stage) {
  return stage == 0 ? image_size : stage_size[stage - 1];
}

// Bias плюс ReLU на месте: индекс смещения — номер фильтра (NCHW).
__global__ void BiasReluKernel(float *y, const float *bias, int filters,
                               int plane, std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) {
    return;
  }
  const int filter = static_cast<int>((i / plane) % filters);
  const float value = y[i] + bias[filter];
  y[i] = value > 0.0f ? value : 0.0f;
}

// Простой bias на месте (линейный слой без ReLU).
__global__ void AddBiasKernel(float *y, const float *bias, int features,
                              std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) {
    return;
  }
  y[i] += bias[i % features];
}

// ReLU на месте: y = max(0, y).
__global__ void ReluForwardKernel(float *y, std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) {
    return;
  }
  y[i] = y[i] > 0.0f ? y[i] : 0.0f;
}

// ReLU backward на месте: dx = dy * (y_post > 0).
__global__ void ReluBackwardKernel(float *dy, const float *y,
                                   std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) {
    return;
  }
  dy[i] = y[i] > 0.0f ? dy[i] : 0.0f;
}

// Градиент bias свёртки: блок на фильтр, сумма по батчу и пространству.
__global__ void ConvBiasGradKernel(const float *dy, int filters, int plane,
                                   std::size_t batch, float *dbias) {
  __shared__ float red[32];
  const int filter = blockIdx.x;
  float partial = 0.0f;
  for (std::size_t n = 0; n < batch; ++n) {
    const float *row = dy + n * filters * plane + filter * plane;
    for (int p = threadIdx.x; p < plane; p += blockDim.x) {
      partial += row[p];
    }
  }
  const float total = BlockReduceSum(partial, red);
  if (threadIdx.x == 0) {
    dbias[filter] = total;
  }
}

// Градиент bias линейного слоя: сумма по батчу на признак.
__global__ void LinearBiasGradKernel(const float *dy, std::size_t batch,
                                     int features, float *dbias) {
  const int feature =
      static_cast<int>(blockIdx.x) * block_threads + threadIdx.x;
  if (feature >= features) {
    return;
  }
  float sum = 0.0f;
  for (std::size_t n = 0; n < batch; ++n) {
    sum += dy[n * features + feature];
  }
  dbias[feature] = sum;
}

// SGD с импульсом на месте: v = momentum*v - lr*grads; params += v.
__global__ void SgdMomentumKernel(float *params, const float *grads,
                                  float *velocity, std::size_t total,
                                  float learning_rate, float momentum) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) {
    return;
  }
  const float step = momentum * velocity[i] - learning_rate * grads[i];
  velocity[i] = step;
  params[i] += step;
}

// Y(N x out) = X(N x in) * W(out x in)^T плюс bias; GEMM в column-major.
int GemmLinear(Network &net, int in_dim, int out_dim, const float *x,
               const float *weight, float *y, std::size_t batch,
               const float *bias) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status = cublasSgemm(
      net.blas, CUBLAS_OP_T, CUBLAS_OP_N, out_dim, static_cast<int>(batch),
      in_dim, &alpha, weight, in_dim, x, in_dim, &beta, y, out_dim);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "ошибка cuBLAS sgemm (forward)\n";
    return 1;
  }
  const std::size_t total = batch * out_dim;
  AddBiasKernel<<<(total + block_threads - 1) / block_threads, block_threads>>>(
      y, bias, out_dim, total);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

// dW(out x in) = dY(N x out)^T * X(N x in).
int GemmWeightGrad(Network &net, int in_dim, int out_dim, const float *x,
                   const float *dy, float *dw, std::size_t batch) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status =
      cublasSgemm(net.blas, CUBLAS_OP_N, CUBLAS_OP_T, in_dim, out_dim,
                  static_cast<int>(batch), &alpha, x, in_dim, dy, out_dim,
                  &beta, dw, in_dim);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "ошибка cuBLAS sgemm (весов)\n";
    return 1;
  }
  return 0;
}

// dX(N x in) = dY(N x out) * W(out x in).
int GemmInputGrad(Network &net, int in_dim, int out_dim, const float *weight,
                  const float *dy, float *dx, std::size_t batch) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status = cublasSgemm(
      net.blas, CUBLAS_OP_N, CUBLAS_OP_N, in_dim, static_cast<int>(batch),
      out_dim, &alpha, weight, in_dim, dy, out_dim, &beta, dx, in_dim);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "ошибка cuBLAS sgemm (входа)\n";
    return 1;
  }
  return 0;
}

// Указатель на градиент стадии i: pool-стадия пишет в dstage, без pool
// стадия совпадает с выходом свёртки, поэтому градиент живёт в dconv[i].
float *StageGrad(Network &net, int stage) {
  return conv_pool[stage] ? net.dstage[stage].Get() : net.dconv[stage].Get();
}

// Указатель на выход стадии i: pool-стадия — stage[i], без pool — conv[i].
const float *StageOut(const Network &net, int stage) {
  return conv_pool[stage] ? net.stage[stage].Get() : net.conv[stage].Get();
}

void DestroyDescriptors(Network *net) {
  for (int i = 0; i < 5; ++i) {
    if (net->conv_x[i] != nullptr) {
      CUDNN_CHECK_VOID(cudnnDestroyTensorDescriptor(net->conv_x[i]));
      net->conv_x[i] = nullptr;
    }
    if (net->conv_y[i] != nullptr) {
      CUDNN_CHECK_VOID(cudnnDestroyTensorDescriptor(net->conv_y[i]));
      net->conv_y[i] = nullptr;
    }
    if (net->conv_w[i] != nullptr) {
      CUDNN_CHECK_VOID(cudnnDestroyFilterDescriptor(net->conv_w[i]));
      net->conv_w[i] = nullptr;
    }
    if (net->pool_y[i] != nullptr) {
      CUDNN_CHECK_VOID(cudnnDestroyTensorDescriptor(net->pool_y[i]));
      net->pool_y[i] = nullptr;
    }
    if (net->conv_desc[i] != nullptr) {
      CUDNN_CHECK_VOID(cudnnDestroyConvolutionDescriptor(net->conv_desc[i]));
      net->conv_desc[i] = nullptr;
    }
    if (net->pool_desc[i] != nullptr) {
      CUDNN_CHECK_VOID(cudnnDestroyPoolingDescriptor(net->pool_desc[i]));
      net->pool_desc[i] = nullptr;
    }
  }
}

int CreateDescriptors(Network *net, std::size_t batch) {
  for (int i = 0; i < 5; ++i) {
    const int in_size = InputSize(i);
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&net->conv_x[i]));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        net->conv_x[i], CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        static_cast<int>(batch), conv_in_channels[i], in_size, in_size));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&net->conv_y[i]));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        net->conv_y[i], CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        static_cast<int>(batch), conv_filters[i], conv_size[i], conv_size[i]));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&net->conv_w[i]));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(
        net->conv_w[i], CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, conv_filters[i],
        conv_in_channels[i], conv_kernel[i], conv_kernel[i]));
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&net->conv_desc[i]));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        net->conv_desc[i], conv_pad[i], conv_pad[i], 1, 1, 1, 1,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    if (conv_pool[i]) {
      CUDNN_CHECK(cudnnCreateTensorDescriptor(&net->pool_y[i]));
      CUDNN_CHECK(cudnnSetTensor4dDescriptor(
          net->pool_y[i], CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
          static_cast<int>(batch), conv_filters[i], stage_size[i],
          stage_size[i]));
      CUDNN_CHECK(cudnnCreatePoolingDescriptor(&net->pool_desc[i]));
      CUDNN_CHECK(cudnnSetPooling2dDescriptor(
          net->pool_desc[i], CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN, 2, 2,
          0, 0, 2, 2));
    }
  }
  return 0;
}

// Максимальный размер workspace по всем свёрткам и фазам.
int QueryWorkspace(Network *net, std::size_t *bytes) {
  std::size_t max_bytes = 0;
  for (int i = 0; i < 5; ++i) {
    size_t size = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        net->cudnn, net->conv_x[i], net->conv_w[i], net->conv_desc[i],
        net->conv_y[i], net->fwd_algo[i], &size));
    max_bytes = size > max_bytes ? size : max_bytes;
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
        net->cudnn, net->conv_x[i], net->conv_y[i], net->conv_desc[i],
        net->conv_w[i], net->bwd_filter_algo[i], &size));
    max_bytes = size > max_bytes ? size : max_bytes;
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        net->cudnn, net->conv_w[i], net->conv_y[i], net->conv_desc[i],
        net->conv_x[i], net->bwd_data_algo[i], &size));
    max_bytes = size > max_bytes ? size : max_bytes;
  }
  *bytes = max_bytes;
  return 0;
}

// Пересоздаёт буферы активаций и дескрипторы под новый batch; вызывается
// из InitNetwork и EnsureBatchSize. Код: 0 — успех, 1 — ошибка.
int ResizeNetwork(Network *net, std::size_t batch) {
  if (batch == 0) {
    return 1;
  }
  DestroyDescriptors(net);
  for (int i = 0; i < 5; ++i) {
    const std::size_t conv_elems =
        batch * conv_filters[i] * conv_size[i] * conv_size[i];
    const std::size_t stage_elems =
        batch * conv_filters[i] * stage_size[i] * stage_size[i];
    net->conv[i] = DeviceBuffer<float>(conv_elems);
    net->stage[i] = DeviceBuffer<float>(stage_elems);
    net->dconv[i] = DeviceBuffer<float>(conv_elems);
    if (conv_pool[i]) {
      net->dstage[i] = DeviceBuffer<float>(stage_elems);
    }
  }
  net->input =
      DeviceBuffer<float>(batch * image_channels * image_size * image_size);
  net->lin1 = DeviceBuffer<float>(batch * lin1_out);
  net->lin1n = DeviceBuffer<float>(batch * lin1_out);
  net->lin2 = DeviceBuffer<float>(batch * lin2_out);
  net->logits = DeviceBuffer<float>(batch * num_classes);
  net->row_mean = DeviceBuffer<float>(batch);
  net->row_rstd = DeviceBuffer<float>(batch);
  net->dlogits = DeviceBuffer<float>(batch * num_classes);
  net->dlin1 = DeviceBuffer<float>(batch * lin1_out);
  net->dlin1n = DeviceBuffer<float>(batch * lin1_out);
  net->dlin2 = DeviceBuffer<float>(batch * lin2_out);
  net->batch = batch;
  // Старый workspace освобождаем до нового: иначе при пересоздании (хвостовой
  // батч в эпохе) старый и новый сосуществуют, и пик VRAM подскакивает на
  // размер workspace (десятки МиБ при батче 64).
  net->workspace = DeviceBuffer<char>();
  if (CreateDescriptors(net, batch) != 0 ||
      QueryWorkspace(net, &net->workspace_bytes) != 0) {
    return 1;
  }
  net->workspace = DeviceBuffer<char>(net->workspace_bytes);
  return 0;
}

// Градиенты двух линейных выходных слоёв: от dlogits до dlin1n (веса и
// смещения, ReLU-маска между слоями). Код: 0 — успех, 1 — ошибка.
int BackwardDensePart(Network &net, std::size_t batch) {
  const std::size_t logit_blocks =
      (num_classes + block_threads - 1) / block_threads;
  LinearBiasGradKernel<<<logit_blocks, block_threads>>>(
      net.dlogits.Get(), batch, num_classes,
      net.grads.Get() + net.seg_off[seg_lin3_b]);
  CUDA_CHECK(cudaGetLastError());
  if (GemmWeightGrad(net, lin2_out, num_classes, net.lin2.Get(),
                     net.dlogits.Get(),
                     net.grads.Get() + net.seg_off[seg_lin3_w], batch) != 0 ||
      GemmInputGrad(net, lin2_out, num_classes,
                    net.params.Get() + net.seg_off[seg_lin3_w],
                    net.dlogits.Get(), net.dlin2.Get(), batch) != 0) {
    return 1;
  }
  const std::size_t lin2_total = batch * lin2_out;
  ReluBackwardKernel<<<(lin2_total + block_threads - 1) / block_threads,
                       block_threads>>>(net.dlin2.Get(), net.lin2.Get(),
                                        lin2_total);
  CUDA_CHECK(cudaGetLastError());
  LinearBiasGradKernel<<<1, block_threads>>>(
      net.dlin2.Get(), batch, lin2_out,
      net.grads.Get() + net.seg_off[seg_lin2_b]);
  CUDA_CHECK(cudaGetLastError());
  if (GemmWeightGrad(net, lin1_out, lin2_out, net.lin1n.Get(), net.dlin2.Get(),
                     net.grads.Get() + net.seg_off[seg_lin2_w], batch) != 0 ||
      GemmInputGrad(net, lin1_out, lin2_out,
                    net.params.Get() + net.seg_off[seg_lin2_w], net.dlin2.Get(),
                    net.dlin1n.Get(), batch) != 0) {
    return 1;
  }
  return 0;
}

// Градиенты блока нормализации и Linear1: от dlin1n до градиента стадии 4
// (ReLU-маска, LayerNorm, веса и смещения). Код: 0 — успех, 1 — ошибка.
int BackwardNormPart(Network &net, std::size_t batch) {
  const std::size_t lin1n_total = batch * lin1_out;
  ReluBackwardKernel<<<(lin1n_total + block_threads - 1) / block_threads,
                       block_threads>>>(net.dlin1n.Get(), net.lin1n.Get(),
                                        lin1n_total);
  CUDA_CHECK(cudaGetLastError());
  if (LayerNormBackward(net.lin1.Get(), net.dlin1n.Get(),
                        net.params.Get() + net.seg_off[seg_ln_gamma],
                        net.row_mean.Get(), net.row_rstd.Get(), batch, lin1_out,
                        net.dlin1.Get(),
                        net.grads.Get() + net.seg_off[seg_ln_gamma],
                        net.grads.Get() + net.seg_off[seg_ln_beta]) != 0) {
    return 1;
  }
  const std::size_t lin1_blocks =
      (lin1_out + block_threads - 1) / block_threads;
  LinearBiasGradKernel<<<lin1_blocks, block_threads>>>(
      net.dlin1.Get(), batch, lin1_out,
      net.grads.Get() + net.seg_off[seg_lin1_b]);
  CUDA_CHECK(cudaGetLastError());
  if (GemmWeightGrad(net, flatten_dim, lin1_out, net.stage[4].Get(),
                     net.dlin1.Get(), net.grads.Get() + net.seg_off[seg_lin1_w],
                     batch) != 0 ||
      GemmInputGrad(net, flatten_dim, lin1_out,
                    net.params.Get() + net.seg_off[seg_lin1_w], net.dlin1.Get(),
                    StageGrad(net, 4), batch) != 0) {
    return 1;
  }
  return 0;
}

// Градиенты пяти свёрточных стадий от градиента стадии 4: backward pooling,
// ReLU, веса и вход свёрток. Код: 0 — успех, 1 — ошибка.
int BackwardConvPart(Network &net, std::size_t batch) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (int i = 4; i >= 0; --i) {
    if (conv_pool[i]) {
      CUDNN_CHECK(cudnnPoolingBackward(
          net.cudnn, net.pool_desc[i], &alpha, net.pool_y[i],
          net.stage[i].Get(), net.pool_y[i], net.dstage[i].Get(), net.conv_y[i],
          net.conv[i].Get(), &beta, net.conv_y[i], net.dconv[i].Get()));
    }
    const std::size_t plane =
        static_cast<std::size_t>(conv_size[i]) * conv_size[i];
    const std::size_t total = batch * conv_filters[i] * plane;
    ReluBackwardKernel<<<(total + block_threads - 1) / block_threads,
                         block_threads>>>(net.dconv[i].Get(), net.conv[i].Get(),
                                          total);
    CUDA_CHECK(cudaGetLastError());
    ConvBiasGradKernel<<<conv_filters[i], block_threads>>>(
        net.dconv[i].Get(), conv_filters[i], static_cast<int>(plane), batch,
        net.grads.Get() + net.seg_off[2 * i + 1]);
    CUDA_CHECK(cudaGetLastError());
    const float *in = i == 0 ? net.input.Get() : StageOut(net, i - 1);
    CUDNN_CHECK(cudnnConvolutionBackwardFilter(
        net.cudnn, &alpha, net.conv_x[i], in, net.conv_y[i], net.dconv[i].Get(),
        net.conv_desc[i], net.bwd_filter_algo[i], net.workspace.Get(),
        net.workspace_bytes, &beta, net.conv_w[i],
        net.grads.Get() + net.seg_off[2 * i]));
    if (i > 0) {
      CUDNN_CHECK(cudnnConvolutionBackwardData(
          net.cudnn, &alpha, net.conv_w[i],
          net.params.Get() + net.seg_off[2 * i], net.conv_y[i],
          net.dconv[i].Get(), net.conv_desc[i], net.bwd_data_algo[i],
          net.workspace.Get(), net.workspace_bytes, &beta, net.conv_x[i],
          StageGrad(net, i - 1)));
    }
  }
  return 0;
}

}  // namespace

int InitNetwork(Network *net, std::size_t batch) {
  CUDNN_CHECK(cudnnCreate(&net->cudnn));
  if (cublasCreate(&net->blas) != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "ошибка cuBLAS create\n";
    return 1;
  }
  std::size_t offset = 0;
  for (std::size_t i = 0; i < seg_count; ++i) {
    net->seg_off[i] = offset;
    offset += seg_size[i];
  }
  net->params = DeviceBuffer<float>(param_total);
  net->grads = DeviceBuffer<float>(param_total);
  net->momentum = DeviceBuffer<float>(param_total);
  CUDA_CHECK(cudaMemset(net->momentum.Get(), 0, param_total * sizeof(float)));
  return ResizeNetwork(net, batch);
}

void DestroyNetwork(Network *net) {
  DestroyDescriptors(net);
  if (net->cudnn != nullptr) {
    CUDNN_CHECK_VOID(cudnnDestroy(net->cudnn));
    net->cudnn = nullptr;
  }
  if (net->blas != nullptr) {
    cublasDestroy(net->blas);
    net->blas = nullptr;
  }
}

std::size_t NetworkParamCount() { return param_total; }

int EnsureBatchSize(Network &net, std::size_t batch) {
  return net.batch == batch ? 0 : ResizeNetwork(&net, batch);
}

std::vector<float> CopyParamsToHost(const Network &net) {
  std::vector<float> params(param_total);
  CUDA_CHECK_R(cudaMemcpy(params.data(), net.params.Get(),
                          param_total * sizeof(float), cudaMemcpyDeviceToHost),
               {});
  return params;
}

int CopyParamsFromHost(Network &net, const std::vector<float> &params) {
  if (params.size() != param_total) {
    return 1;
  }
  CUDA_CHECK(cudaMemcpy(net.params.Get(), params.data(),
                        param_total * sizeof(float), cudaMemcpyHostToDevice));
  return 0;
}

int ForwardNetwork(Network &net, const float *x) {
  const std::size_t batch = net.batch;
  CUDA_CHECK(cudaMemcpyAsync(
      net.input.Get(), x,
      batch * image_channels * image_size * image_size * sizeof(float),
      cudaMemcpyDeviceToDevice));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (int i = 0; i < 5; ++i) {
    const float *in = i == 0 ? net.input.Get() : StageOut(net, i - 1);
    CUDNN_CHECK(cudnnConvolutionForward(
        net.cudnn, &alpha, net.conv_x[i], in, net.conv_w[i],
        net.params.Get() + net.seg_off[2 * i], net.conv_desc[i],
        net.fwd_algo[i], net.workspace.Get(), net.workspace_bytes, &beta,
        net.conv_y[i], net.conv[i].Get()));
    const std::size_t plane =
        static_cast<std::size_t>(conv_size[i]) * conv_size[i];
    const std::size_t total = batch * conv_filters[i] * plane;
    BiasReluKernel<<<(total + block_threads - 1) / block_threads,
                     block_threads>>>(
        net.conv[i].Get(), net.params.Get() + net.seg_off[2 * i + 1],
        conv_filters[i], static_cast<int>(plane), total);
    CUDA_CHECK(cudaGetLastError());
    if (conv_pool[i]) {
      CUDNN_CHECK(cudnnPoolingForward(net.cudnn, net.pool_desc[i], &alpha,
                                      net.conv_y[i], net.conv[i].Get(), &beta,
                                      net.pool_y[i], net.stage[i].Get()));
    }
  }
  if (GemmLinear(net, flatten_dim, lin1_out, net.stage[4].Get(),
                 net.params.Get() + net.seg_off[seg_lin1_w], net.lin1.Get(),
                 batch, net.params.Get() + net.seg_off[seg_lin1_b]) != 0) {
    return 1;
  }
  if (LayerNormForward(
          net.lin1.Get(), net.params.Get() + net.seg_off[seg_ln_gamma],
          net.params.Get() + net.seg_off[seg_ln_beta], batch, lin1_out, ln_eps,
          net.lin1n.Get(), net.row_mean.Get(), net.row_rstd.Get()) != 0) {
    return 1;
  }
  const std::size_t relu_total = batch * lin1_out;
  ReluForwardKernel<<<(relu_total + block_threads - 1) / block_threads,
                      block_threads>>>(net.lin1n.Get(), relu_total);
  CUDA_CHECK(cudaGetLastError());
  if (GemmLinear(net, lin1_out, lin2_out, net.lin1n.Get(),
                 net.params.Get() + net.seg_off[seg_lin2_w], net.lin2.Get(),
                 batch, net.params.Get() + net.seg_off[seg_lin2_b]) != 0) {
    return 1;
  }
  const std::size_t lin2_total = batch * lin2_out;
  ReluForwardKernel<<<(lin2_total + block_threads - 1) / block_threads,
                      block_threads>>>(net.lin2.Get(), lin2_total);
  CUDA_CHECK(cudaGetLastError());
  return GemmLinear(net, lin2_out, num_classes, net.lin2.Get(),
                    net.params.Get() + net.seg_off[seg_lin3_w],
                    net.logits.Get(), batch,
                    net.params.Get() + net.seg_off[seg_lin3_b]);
}

int BackwardNetwork(Network &net, const int *labels) {
  const std::size_t batch = net.batch;
  if (SoftmaxCrossEntropyBackward(net.logits.Get(), labels, batch, num_classes,
                                  net.dlogits.Get()) != 0) {
    return 1;
  }
  if (BackwardDensePart(net, batch) != 0 || BackwardNormPart(net, batch) != 0 ||
      BackwardConvPart(net, batch) != 0) {
    return 1;
  }
  return 0;
}

int SgdMomentumStep(Network &net, float learning_rate, float momentum) {
  SgdMomentumKernel<<<(param_total + block_threads - 1) / block_threads,
                      block_threads>>>(net.params.Get(), net.grads.Get(),
                                       net.momentum.Get(), param_total,
                                       learning_rate, momentum);
  CUDA_CHECK(cudaGetLastError());
  return 0;
}

int InitRandomWeights(Network &net, std::uint32_t seed) {
  std::mt19937 gen(seed);
  std::vector<float> params(param_total, 0.0f);
  const float fan_in[seg_count] = {
      static_cast<float>(conv_in_channels[0]) * conv_kernel[0] * conv_kernel[0],
      0.0f,
      static_cast<float>(conv_in_channels[1]) * conv_kernel[1] * conv_kernel[1],
      0.0f,
      static_cast<float>(conv_in_channels[2]) * conv_kernel[2] * conv_kernel[2],
      0.0f,
      static_cast<float>(conv_in_channels[3]) * conv_kernel[3] * conv_kernel[3],
      0.0f,
      static_cast<float>(conv_in_channels[4]) * conv_kernel[4] * conv_kernel[4],
      0.0f,
      static_cast<float>(flatten_dim),
      0.0f,
      1.0f,
      0.0f,
      static_cast<float>(lin1_out),
      0.0f,
      static_cast<float>(lin2_out),
      0.0f};
  for (std::size_t seg = 0; seg < seg_count; ++seg) {
    if (fan_in[seg] <= 0.0f) {
      continue;  // смещения остаются нулями
    }
    if (seg == seg_ln_gamma) {
      for (std::size_t j = 0; j < lin1_out; ++j) {
        params[net.seg_off[seg] + j] = 1.0f;
      }
      continue;
    }
    std::normal_distribution<float> noise(0.0f, std::sqrt(2.0f / fan_in[seg]));
    for (std::size_t j = 0; j < seg_size[seg]; ++j) {
      params[net.seg_off[seg] + j] = noise(gen);
    }
  }
  return CopyParamsFromHost(net, params);
}