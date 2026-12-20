// Lab 5: обучение — цикл эпох, подготовка батчей, SGD с импульсом,
// запись чекпоинта.

#ifndef LAB5_TRAIN_CUH_
#define LAB5_TRAIN_CUH_

#include <string>

#include "config.h"

struct TrainRequest {
  std::string input;   // обучающий датасет
  std::string output;  // путь чекпоинта
  TrainConfig config;  // параметры обучения
};

// Обучает сеть с нуля и записывает чекпоинт в output.
// Код: 0 — успех, 1 — ошибка выполнения, 2 — ошибка входных данных.
int RunTraining(const TrainRequest &req);

#endif  // LAB5_TRAIN_CUH_