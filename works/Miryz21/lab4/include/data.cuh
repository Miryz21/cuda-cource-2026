// Lab 4: датасет — чтение точек из файла и резидентность на GPU.
// Train читает пары 'x y' (по одной на строку), eval — только x.
// Батчи — смещения в device-массивах; последний батч может быть укорочен.

#ifndef LAB4_DATA_CUH_
#define LAB4_DATA_CUH_

#include <string>

#include "common.cuh"

// Датасет точек на GPU: x — входы, y — метки (в eval-режиме пуст).
struct Dataset {
  int count = 0;   // число точек
  DeviceBuffer x;  // входы
  DeviceBuffer y;  // метки; в eval-режиме пуст
};

// View батча на device-массивы: указатели на первые точки и фактический
// размер. Предусловия: index < BatchCount(...), batch_size > 0.
struct Batch {
  const float *x = nullptr;
  const float *y = nullptr;  // nullptr в eval-режиме
  int size = 0;
};

// Число батчей, покрывающих n точек при заданном размере батча.
int BatchCount(int n, int batch_size);

// Батч с данным индексом (смещения в ds.x / ds.y).
Batch GetBatch(const Dataset &ds, int index, int batch_size);

// Читает обучающий датасет: пары 'x y', по одной на строку.
// False при ошибке чтения/разбора или пустом файле — ошибка входа (код 2).
bool LoadTrainDataset(const std::string &path, Dataset &out);

// Читает eval-датасет: только x, по одному на строку (y остаётся пустым).
// False при ошибке чтения/разбора или пустом файле — ошибка входа (код 2).
bool LoadEvalDataset(const std::string &path, Dataset &out);

#endif  // LAB4_DATA_CUH_
