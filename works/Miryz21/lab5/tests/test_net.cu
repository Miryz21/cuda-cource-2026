// Lab 5: тест сети: веса инициализируются детерминированно (InitRandomWeights,
// зерно 42), forward и backward печатаются DUMP-строками. Скрипт
// check_net_torch.py читает тот же DUMP и сверяет активации и срезы градиентов
// с torch-эталоном той же архитектуры.
//
// Teги: meta_sizes (размеры сегментов params), meta_labels, w_params (веса),
// fwd_x, fwd_stage0..4 (выходы стадий), fwd_lin1, fwd_lin1n, fwd_lin2,
// fwd_logits, grad_idx<seg>/grad_seg<seg> (64 среза градиента сегмента).

#include <cuda_runtime.h>

#include <cstdio>
#include <random>
#include <vector>

#include "common.cuh"
#include "config.h"
#include "net.cuh"

namespace {

// Сегменты и их размеры дублируются в python по тегу meta_sizes; порядок
// совпадает с enum Segment в net.cuh.
constexpr std::size_t seg_size_local[seg_count] = {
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

constexpr std::size_t param_total_local = [] {
  std::size_t sum = 0;
  for (std::size_t i = 0; i < seg_count; ++i) {
    sum += seg_size_local[i];
  }
  return sum;
}();

void DumpFloats(const char *tag, const float *data, std::size_t count) {
  std::printf("DUMP %s", tag);
  for (std::size_t i = 0; i < count; ++i) {
    std::printf(" %.9g", data[i]);
  }
  std::printf("\n");
}

void DumpInts(const char *tag, const std::vector<int> &values) {
  std::printf("DUMP %s", tag);
  for (const int value : values) {
    std::printf(" %d", value);
  }
  std::printf("\n");
}

std::vector<float> ToHost(const DeviceBuffer<float> &buf, std::size_t count) {
  std::vector<float> host(count);
  cudaMemcpy(host.data(), buf.Get(), count * sizeof(float),
             cudaMemcpyDeviceToHost);
  return host;
}

// DUMP мета-данных, весов и активаций forward: стадии, линейные слои, логиты.
void DumpForward(Network &net, const std::vector<float> &x,
                 const std::vector<int> &labels, std::size_t batch) {
  std::vector<int> sizes(seg_count);
  for (std::size_t i = 0; i < seg_count; ++i) {
    sizes[i] = static_cast<int>(seg_size_local[i]);
  }
  DumpInts("meta_sizes", sizes);
  DumpInts("meta_labels", labels);
  DumpFloats("w_params", ToHost(net.params, param_total_local).data(),
             param_total_local);
  DumpFloats("fwd_x", x.data(), x.size());
  for (int i = 0; i < 5; ++i) {
    // Выход стадии i: pool-стадия — stage[i], без pool — conv[i].
    const DeviceBuffer<float> &out = conv_pool[i] ? net.stage[i] : net.conv[i];
    const std::size_t side = stage_size[i];
    const std::size_t count = batch * conv_filters[i] * side * side;
    char tag[16];
    std::snprintf(tag, sizeof(tag), "fwd_stage%d", i);
    DumpFloats(tag, ToHost(out, count).data(), count);
  }
  DumpFloats("fwd_lin1", ToHost(net.lin1, batch * lin1_out).data(),
             batch * lin1_out);
  DumpFloats("fwd_lin1n", ToHost(net.lin1n, batch * lin1_out).data(),
             batch * lin1_out);
  DumpFloats("fwd_lin2", ToHost(net.lin2, batch * lin2_out).data(),
             batch * lin2_out);
  DumpFloats("fwd_logits", ToHost(net.logits, batch * num_classes).data(),
             batch * num_classes);
}

// Срез градиента каждого сегмента: 64 индекса с равным шагом плюс сами
// индексы (torch-эталон берёт те же позиции).
void DumpGradSlices(const Network &net) {
  const std::vector<float> grads = ToHost(net.grads, param_total_local);
  for (std::size_t seg = 0; seg < seg_count; ++seg) {
    const std::size_t size = seg_size_local[seg];
    const std::size_t step = size < 64 ? 1 : size / 64;
    std::vector<int> indices;
    std::vector<float> values;
    for (std::size_t k = 0; k < 64 && k * step < size; ++k) {
      indices.push_back(static_cast<int>(k * step));
      values.push_back(grads[net.seg_off[seg] + k * step]);
    }
    char tag[24];
    std::snprintf(tag, sizeof(tag), "grad_idx%zu", seg);
    DumpInts(tag, indices);
    std::snprintf(tag, sizeof(tag), "grad_seg%zu", seg);
    DumpFloats(tag, values.data(), values.size());
  }
}

}  // namespace

int main() {
  constexpr std::size_t batch = 2;
  Network net;
  if (InitNetwork(&net, batch) != 0) {
    std::printf("FAIL: инициализация сети\n");
    return 1;
  }
  if (InitRandomWeights(net, 42) != 0) {
    std::printf("FAIL: инициализация весов\n");
    return 1;
  }

  std::mt19937 gen(7);
  std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
  std::vector<float> x(batch * image_channels * image_size * image_size);
  for (float &value : x) {
    value = noise(gen);
  }
  std::vector<int> labels(batch);
  for (int &label : labels) {
    label = static_cast<int>(gen() % num_classes);
  }
  DeviceBuffer<float> d_x(x.size());
  cudaMemcpy(d_x.Get(), x.data(), x.size() * sizeof(float),
             cudaMemcpyHostToDevice);
  DeviceBuffer<int> d_labels(labels.size());
  cudaMemcpy(d_labels.Get(), labels.data(), labels.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  if (ForwardNetwork(net, d_x.Get()) != 0) {
    std::printf("FAIL: forward сети\n");
    return 1;
  }
  if (BackwardNetwork(net, d_labels.Get()) != 0) {
    std::printf("FAIL: backward сети\n");
    return 1;
  }
  DumpForward(net, x, labels, batch);
  DumpGradSlices(net);
  std::printf("тест сети: DUMP готов\n");
  DestroyNetwork(&net);
  return 0;
}