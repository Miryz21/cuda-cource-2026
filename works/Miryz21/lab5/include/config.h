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

// Параметры обучения. Значения подобраны на val-сплите (таблица — в README).
struct TrainConfig {
  std::uint32_t seed = default_seed;  // зерно ГСЧ (инициализация + тасовка)
  float learning_rate = 0.05f;  // шаг SGD
  float momentum = 0.9f;        // коэффициент импульса SGD
  int epochs = 100;  // число проходов по обучающей выборке
  int batch_size = 64;  // размер мини-батча
  bool augment = false;  // crop+flip на GPU; по умолчанию выключено
};

#endif  // LAB5_CONFIG_H_