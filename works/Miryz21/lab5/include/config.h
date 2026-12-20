// Lab 5: общий конфиг — формат данных, нормализация, параметры обучения.
//
// Единый источник истины для дефолтов (документируются в README): проверка
// запускает программу без дополнительных настроек обучения. Значения
// нормализации посчитаны по train-части после выделения validation
// (tools/prepare_cifar.py).

#ifndef LAB5_CONFIG_H_
#define LAB5_CONFIG_H_

#include <cstdint>

// Формат записи CIFAR-100 из задания: coarse-метка, fine-метка, затем
// плоскости R, G, B по 1024 байта (пиксели по строкам).
constexpr int record_size = 3074;
constexpr int label_bytes = 2;
constexpr int image_size = 32;
constexpr int image_channels = 3;
constexpr int plane_size = image_size * image_size;  // байт на канал
constexpr int num_classes = 100;  // fine-метки 0..99, coarse 0..19

// Нормализация по каналам: (пиксель/255 - mean) / std; std с делением на N,
// без поправки на смещение (та же конвенция, что у дисперсии в LayerNorm).
constexpr float norm_mean[image_channels] = {0.506916f, 0.486303f, 0.440760f};
constexpr float norm_std[image_channels] = {0.267468f, 0.256565f, 0.276287f};

// Зерно для инициализации весов и тасовки мини-батчей. Зафиксировано для
// воспроизводимости; std::mt19937 конструируется из этого значения.
constexpr std::uint32_t default_seed = 42;

// Свёрточные слои AlexNet-style (таблица задания): фильтры, ядро, padding;
// pool после ReLU стоит у слоёв 0, 1, 4. Каналов на входе i-го свёрточного
// слоя: 3, затем фильтры предыдущего слоя.
constexpr int conv_filters[5] = {64, 192, 384, 256, 256};
constexpr int conv_kernel[5] = {3, 5, 3, 3, 3};
constexpr int conv_pad[5] = {1, 2, 1, 1, 1};
constexpr bool conv_pool[5] = {true, true, false, false, true};
// Канал на входе свёртки i: 3 для первой, иначе фильтры предыдущей.
constexpr int conv_in_channels[5] = {image_channels, 64, 192, 384, 256};
// Пространственный размер выхода свёртки i до pool: 32, 16, 8, 8, 8.
constexpr int conv_size[5] = {32, 16, 8, 8, 8};
// Размер выхода стадии i после свёртки и pool: 16, 8, 8, 8, 4.
constexpr int stage_size[5] = {16, 8, 8, 8, 4};

// Полносвязная часть: flatten (256*4*4), Linear1+LayerNorm+ReLU, Linear2+
// ReLU, Linear3 (логиты). LayerNorm по 512 признакам одной строки.
constexpr int flatten_dim = conv_filters[4] * stage_size[4] * stage_size[4];
constexpr int lin1_out = 512;
constexpr int lin2_out = 256;
constexpr float ln_eps = 1e-5f;  // epsilon LayerNorm

// Параметры обучения. Значения подобраны на val-сплите (таблица — в README).
struct TrainConfig {
  std::uint32_t seed = default_seed;  // зерно ГСЧ (инициализация + тасовка)
  float learning_rate = 0.01f;  // шаг SGD
  float momentum = 0.9f;        // коэффициент импульса SGD
  int epochs = 100;  // число проходов по обучающей выборке
  int batch_size = 64;  // размер мини-батча
  bool augment = false;  // crop+flip на GPU; по умолчанию выключено
};

#endif  // LAB5_CONFIG_H_