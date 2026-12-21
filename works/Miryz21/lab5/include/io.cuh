// Lab 5: ввод-вывод — загрузчик бинарного формата CIFAR-100 и формат файла
// чекпоинта.
//
// Формат чекпоинта: магическое число uint32, версия uint32, число параметров
// uint64, затем count значений float32 в порядке сегментов net.cuh. Чтение
// сверяет магическое число, версию, число параметров и точный размер файла;
// любое расхождение — ошибка входных данных (код 2).

#ifndef LAB5_IO_CUH_
#define LAB5_IO_CUH_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// --- Датасет и нарезка на батчи. ---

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

// --- Чекпоинт: заголовок и веса FP32. ---

constexpr std::uint32_t checkpoint_magic = 0x6B354C31u;
constexpr std::uint32_t checkpoint_version = 1;
constexpr std::size_t checkpoint_header_size = 16;  // 4 + 4 + 8 байт

// Записывает params в path (файл перезаписывается).
// Код: 0 — успех, 1 — ошибка файла.
int WriteCheckpoint(const std::string &path, const std::vector<float> &params);

// Читает веса из path; expected — сколько параметров должно быть в файле.
// Код: 0 — успех, 2 — файл отсутствует, пуст или повреждён.
int ReadCheckpoint(const std::string &path, std::size_t expected,
                   std::vector<float> *params);

#endif  // LAB5_IO_CUH_