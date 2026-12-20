// Lab 5: загрузчик бинарного формата CIFAR-100 и нарезка на батчи.

#ifndef LAB5_DATA_CUH_
#define LAB5_DATA_CUH_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Вся выборка на хосте: пиксели плоскостями R/G/B (count*3072 байт) и
// fine-метки. Coarse-метки проверяются при загрузке и отбрасываются:
// в обучении и предсказаниях они не используются.
struct Dataset {
  std::size_t count = 0;
  std::vector<std::uint8_t> pixels;
  std::vector<std::uint8_t> fine;
};

// Батч: указатель на пиксели внутри датасета (без копирования) и фактический
// размер; хвостовой батч меньше batch_size.
struct Batch {
  const std::uint8_t *pixels = nullptr;
  std::size_t size = 0;
};

// Читает и проверяет файл: непустой, целое число записей, метки в диапазоне
// (coarse 0..19, fine 0..99). Код: 0 — успех, 2 — ошибка входных данных.
int LoadCifarDataset(const std::string &path, Dataset *ds);

// Число батчей при нарезке count примеров на батчи по batch_size.
std::size_t BatchCount(std::size_t count, std::size_t batch_size);

// Батч с индексом idx: сдвиг idx*batch_size, размер — остаток.
Batch GetBatch(const Dataset &ds, std::size_t idx, std::size_t batch_size);

#endif  // LAB5_DATA_CUH_