// Lab 5: exclusive scan маски и scatter индексов ошибок (компакция).

#ifndef LAB5_COMPACT_CUH_
#define LAB5_COMPACT_CUH_

#include <cstddef>

#include "common.cuh"

// Результат компакции: плотный список исходных индексов элементов маски,
// равных 1 (в порядке входа), и его точная длина.
struct CompactResult {
  DeviceBuffer<int> indices;  // device-массив длиной count
  std::size_t count = 0;
};

// Полный конвейер на GPU: scan внутри блоков, scan сумм блоков, распространение
// смещений и scatter. mask — device-массив из нулей и единиц длины n.
// Ограничение: число блоков скана не больше 1024 (иначе код 1). Пустая маска
// (count == 0) допустима: indices пуст.
int CompactByMask(const int *mask, std::size_t n, CompactResult *result);

#endif  // LAB5_COMPACT_CUH_