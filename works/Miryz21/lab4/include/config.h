// Lab 4: общий конфиг — параметры обучения и архитектура сети.
//
// Единый источник истины для дефолтов (документируются в README): проверка
// запускает программу без дополнительных настроек обучения. Конфиг собирается
// в main и явно передаётся в train/eval и слои — без глобальных mutable
// переменных.

#ifndef LAB4_CONFIG_H_
#define LAB4_CONFIG_H_

#include <cstdint>

// Архитектура сети, фиксирована заданием: 1 -> 16 -> 1.
constexpr int kInputDim = 1;
constexpr int kHiddenDim = 16;
constexpr int kOutputDim = 1;

// Общее число параметров сети: 16 весов и 16 смещений скрытого слоя,
// 16 весов и 1 смещение выходного. Единый источник истины для SgdStep
// (конфигурация запуска ядра) и проверки размера чекпоинта.
constexpr int kParamCount =
    kInputDim * kHiddenDim + kHiddenDim + kHiddenDim * kOutputDim + kOutputDim;

// Число потоков в блоке Map/Reduce-ядер (конвенция лекций). Shared-тайл
// MseKernel масштабируется под это значение.
constexpr int kThreads = 256;

// Зерно для инициализации весов и тасовки мини-батчей. Зафиксировано для
// воспроизводимости; std::mt19937 конструируется из этого значения в точках
// использования.
constexpr std::uint32_t kDefaultSeed = 42;

// Параметры обучения. Стартовые значения — подлежат подбору на val-сплите
// (в задании есть отдельный шаг «подбор параметров»).
struct TrainConfig {
  std::uint32_t seed = kDefaultSeed;  // зерно ГСЧ (инициализация + тасовка)
  float learning_rate = 0.05f;  // шаг SGD
  int epochs = 500;  // число проходов по обучающей выборке
  int batch_size = 64;  // размер мини-батча
};

#endif  // LAB4_CONFIG_H_
