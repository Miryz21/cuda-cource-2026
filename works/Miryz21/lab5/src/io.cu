// Lab 5: реализация загрузчика бинарного формата CIFAR-100 и чтение/запись
// чекпоинта (формат — io.cuh).

#include <cstdio>
#include <cstring>
#include <fstream>

#include "config.h"
#include "io.cuh"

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

// Читает ровно size байт из stream в buf; ложь — поток короче или ошибка.
bool ReadExact(std::ifstream &in, void *buf, std::size_t size) {
  in.read(static_cast<char *>(buf), static_cast<std::streamsize>(size));
  return in.gcount() == static_cast<std::streamsize>(size);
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

int WriteCheckpoint(const std::string &path, const std::vector<float> &params) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return 1;
  }
  const std::uint32_t magic = checkpoint_magic;
  const std::uint32_t version = checkpoint_version;
  const std::uint64_t count = params.size();
  out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
  out.write(reinterpret_cast<const char *>(&version), sizeof(version));
  out.write(reinterpret_cast<const char *>(&count), sizeof(count));
  if (!params.empty()) {
    out.write(reinterpret_cast<const char *>(params.data()),
              static_cast<std::streamsize>(params.size() * sizeof(float)));
  }
  return out.good() ? 0 : 1;
}

int ReadCheckpoint(const std::string &path, std::size_t expected,
                   std::vector<float> *params) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return 2;
  }
  std::uint32_t magic = 0;
  std::uint32_t version = 0;
  std::uint64_t count = 0;
  if (!ReadExact(in, &magic, sizeof(magic)) ||
      !ReadExact(in, &version, sizeof(version)) ||
      !ReadExact(in, &count, sizeof(count))) {
    return 2;
  }
  if (magic != checkpoint_magic || version != checkpoint_version ||
      count != expected) {
    return 2;
  }
  params->assign(count, 0.0f);
  if (!ReadExact(in, params->data(),
                 static_cast<std::size_t>(count) * sizeof(float))) {
    return 2;
  }
  // После весов файл должен закончиться: лишие байты — повреждение.
  in.seekg(0, std::ios::end);
  const std::streamoff end = in.tellg();
  if (end != static_cast<std::streamoff>(checkpoint_header_size) +
                 static_cast<std::streamoff>(count) * sizeof(float)) {
    return 2;
  }
  return 0;
}