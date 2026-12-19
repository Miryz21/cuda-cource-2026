// Lab 4: датасет — чтение файлов точек на хосте и загрузка на GPU.
// Формат train: пары 'x y'; формат eval: только x.

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "data.cuh"

namespace {

// Читает следующую непустую строку; false — конец файла.
bool NextLine(std::istream &in, std::string &line) {
  while (std::getline(in, line)) {
    if (!line.empty()) {
      return true;
    }
  }
  return false;
}

// Читает файл: need_y — пары 'x y', иначе только x.
// Разбор строгий: мусор после числа — ошибка.
// False — файл не открылся или строка не разобрана.
bool ReadPoints(const std::string &path, bool need_y, std::vector<float> &xs,
                std::vector<float> &ys) {
  std::ifstream file(path);
  if (!file) {
    std::cerr << "Не удаётся открыть файл: " << path << "\n";
    return false;
  }
  std::string line;
  while (NextLine(file, line)) {
    std::istringstream ss(line);
    float x = 0.0f;
    float y = 0.0f;
    char extra = '\0';
    const bool ok_x = static_cast<bool>(ss >> x);
    const bool ok_y = !need_y || static_cast<bool>(ss >> y);
    const bool ok_tail = !(ss >> extra);  // хвоста после числа нет
    if (!ok_x || !ok_y || !ok_tail) {
      std::cerr << "Не разобрана строка: '" << line << "'\n";
      return false;
    }
    xs.push_back(x);
    if (need_y) {
      ys.push_back(y);
    }
  }
  return true;
}

// H2D-копия одним cudaMemcpy. retval=false — функция возвращает bool.
bool Upload(const std::vector<float> &host, DeviceBuffer &out) {
  out = DeviceBuffer(host.size());
  CUDA_CHECK_R(cudaMemcpy(out.Get(), host.data(), host.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               false);
  return true;
}

}  // namespace

// Число батчей: деление с округлением вверх (+bs-1 перепрыгивает остаток).
int BatchCount(int n, int batch_size) {
  return (n + batch_size - 1) / batch_size;
}

// Батч: смещение в ds.x/ds.y и фактический размер.
// Предусловие: index < BatchCount(ds.count, batch_size).
Batch GetBatch(const Dataset &ds, int index, int batch_size) {
  const int offset = index * batch_size;  // начало батча
  Batch batch;
  // Арифметика указателей — в элементах; в eval y пуст — guard от nullptr.
  batch.x = ds.x.Get() + offset;
  batch.y = ds.y.Get() != nullptr ? ds.y.Get() + offset : nullptr;
  // Последний батч — фактический размер (задание, строка 20).
  batch.size = std::min(batch_size, ds.count - offset);
  return batch;
}

bool LoadTrainDataset(const std::string &path, Dataset &out) {
  std::vector<float> xs;
  std::vector<float> ys;
  if (!ReadPoints(path, true, xs, ys)) {
    return false;
  }
  if (xs.empty()) {
    std::cerr << "Пустой файл: " << path << "\n";
    return false;
  }
  out.count = static_cast<int>(xs.size());
  return Upload(xs, out.x) && Upload(ys, out.y);
}

bool LoadEvalDataset(const std::string &path, Dataset &out) {
  std::vector<float> xs;
  std::vector<float> ys;
  if (!ReadPoints(path, false, xs, ys)) {
    return false;
  }
  if (xs.empty()) {
    std::cerr << "Пустой файл: " << path << "\n";
    return false;
  }
  out.count = static_cast<int>(xs.size());
  return Upload(xs, out.x);  // eval без меток — y остаётся пустым
}
