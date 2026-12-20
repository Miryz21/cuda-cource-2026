// Lab 5: реализация загрузчика бинарного формата CIFAR-100.

#include <cstdio>
#include <cstring>

#include "config.h"
#include "data.cuh"

namespace {

// Читает одну запись, проверяет метки и копирует плоскости пикселей.
// Код: 0 — успех, 2 — ошибка записи (обрыв файла или метка вне диапазона).
int ReadRecord(std::FILE *file, Dataset *ds, std::size_t idx,
               std::uint8_t *record) {
  if (std::fread(record, 1, record_size, file) !=
      static_cast<std::size_t>(record_size)) {
    return 2;
  }
  const int coarse = record[0];
  const int fine = record[1];
  if (coarse > 19 || fine > num_classes - 1) {
    return 2;
  }
  std::memcpy(ds->pixels.data() + idx * image_channels * plane_size,
              record + label_bytes, image_channels * plane_size);
  ds->fine[idx] = static_cast<std::uint8_t>(fine);
  return 0;
}

}  // namespace

int LoadCifarDataset(const std::string &path, Dataset *ds) {
  std::FILE *file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return 2;
  }
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  // Пустой файл или усечённый (не кратное record_size) — ошибка входа.
  if (size <= 0 || size % record_size != 0) {
    std::fclose(file);
    return 2;
  }
  const std::size_t count = static_cast<std::size_t>(size) / record_size;
  ds->count = count;
  ds->pixels.resize(count * image_channels * plane_size);
  ds->fine.resize(count);
  std::vector<std::uint8_t> record(record_size);
  for (std::size_t i = 0; i < count; ++i) {
    if (ReadRecord(file, ds, i, record.data()) != 0) {
      std::fclose(file);
      return 2;
    }
  }
  std::fclose(file);
  return 0;
}

std::size_t BatchCount(std::size_t count, std::size_t batch_size) {
  return (count + batch_size - 1) / batch_size;
}

Batch GetBatch(const Dataset &ds, std::size_t idx, std::size_t batch_size) {
  const std::size_t offset = idx * batch_size;
  const std::size_t rest = ds.count - offset;
  const std::size_t size = rest < batch_size ? rest : batch_size;
  return Batch{ds.pixels.data() + offset * image_channels * plane_size, size};
}