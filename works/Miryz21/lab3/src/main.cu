// Lab 3: CLI-обвес над ядрами Собеля из src/kernels.cu.
//
// Читает 8-битный PNG (--input, RGB или grayscale), переводит в grayscale на
// хосте по целочисленной формуле Y = (299R + 587G + 114B + 500) / 1000,
// применяет оператор Собеля ядром одного из восьми режимов (четыре метода ×
// naive/tiled: global / global2 / global3 / global4 / shared / shared2 /
// shared3 / shared4) и пишет одноканальный 8-битный PNG (--output) того же
// размера. Время замеряется раздельно: чтение+grayscale, H2D, ядро (медиана
// после прогрева), D2H, запись.
// Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные аргументы или
// вход.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "kernels.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_system_header.h"

// Проверка CUDA-вызова с выходом из функции заданным значением (в RunFilter —
// 1). Один if без do-while: каждое место проверки стоит анализатору один
// оператор и не увеличивает когнитивную сложность функции.
#define CUDA_CHECK(call) CUDA_CHECK_R((call), 1)
#define CUDA_CHECK_R(call, retval)                                                \
  if (const cudaError_t err_ = (call); err_ != cudaSuccess) {                     \
    std::cerr << "CUDA ошибка: " << cudaGetErrorString(err_) << " (строка " \
              << __LINE__ << ")\n";                                               \
    return retval;                                                                \
  }
#define CUDA_CHECK_VOID(call)                                                     \
  if (const cudaError_t err_ = (call); err_ != cudaSuccess) {                     \
    std::cerr << "CUDA ошибка: " << cudaGetErrorString(err_) << " (строка " \
              << __LINE__ << ")\n";                                               \
    return;                                                                       \
  }

namespace {

struct Options {
  std::string input;
  std::string output;
  std::string mode = "global";
  int tile_w = -1;
  int tile_h = -1;
  int repeat = 10;
  int warmup = 1;
};

void PrintHelp() {
  std::cout
      << "Lab 3: оператор Собеля на GPU (четыре метода × naive/tiled ядра).\n"
      << "Использование: ./submission --input <файл.png> --output <файл.png> "
         "[--mode "
         "global|global2|global3|global4|shared|shared2|shared3|shared4] "
         "[--tile-w N] [--tile-h N] "
         "[--repeat n] [--warmup n]\n"
         "Вход: 8-битный PNG без прозрачности (RGB или готовый grayscale). "
         "Выход: одноканальный 8-битный PNG того же размера.\n"
         "Grayscale: Y = (299R + 587G + 114B + 500) / 1000 (целочисленное "
         "деление).\n"
         "Режимы — четыре метода, у каждого простой (naive) вариант, читающий "
         "из global memory, и tiled-вариант, грузующий данные в shared memory "
         "(экономия обращений):\n"
         "  метод 1, горизонтальный последовательный проход по матрице: global "
         "— окно 3×3 читается из global memory (по умолчанию); shared — тайл с "
         "halo ширины 1 в shared memory;\n"
         "  метод 2, квадратное ядро 2×2 (4 значения на поток): global2 — "
         "union-окно 5×5 в регистрах; shared2 — тайл с halo ширины 2, один "
         "поток считает 2×2 выхода;\n"
         "  метод 3, скользящее вертикальное окно в виде столбца: global3 / "
         "shared3 — поток считает 8 выходов столбца, окно едет вниз (shared3 — "
         "из тайла 34x66);\n"
         "  метод 4, скользящее окно ширины 2: global4 / shared4 — поток "
         "считает 2 колонки на 8 строк (окно-полоса 3x4 едет вниз; shared4 — "
         "из "
         "тайла 66x66 с halo 1).\n"
         "Конфигурации тайла: shared — 16x16, 16x32, 32x8, 32x16, 32x32, "
         "64x8, 64x16, 128x8 (блок не более 1024 потоков); "
         "shared2 — 32x32, 32x64, 64x16, 64x32, 128x16. По умолчанию: shared "
         "32x8, shared2 64x16; в global-режимах тайловые параметры "
         "игнорируются.\n"
         "На внешней рамке выход равен нулю; при ширине или высоте меньше трёх "
         "нулевым будет всё изображение.\n"
         "--repeat — число замеров ядра после прогрева (по умолчанию 10); "
         "--warmup — число прогревочных запусков (по умолчанию 1).\n"
         "Время печатается раздельно: чтение+grayscale, H2D, ядро, D2H, "
         "запись.\n"
         "Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные "
         "аргументы или вход (нечитаемый файл).\n";
}

float MedianOf(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  const size_t mid = v.size() / 2;
  return v.empty() ? 0.0f
                   : (v.size() % 2 ? v[mid] : (v[mid - 1] + v[mid]) * 0.5f);
}

bool ParseInt(const char *s, int &v) {
  char *end = nullptr;
  const long r = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || r < 0 || r > INT32_MAX) {
    return false;
  }
  v = static_cast<int>(r);
  return true;
}

// Читает PNG, приводит к RGB и переводит в grayscale целочисленной формулой.
bool LoadGray(const std::string &path, int &w, int &h,
              std::vector<uint8_t> &gray) {
  int iw = 0;
  int ih = 0;
  int ch = 0;
  unsigned char *rgb = stbi_load(path.c_str(), &iw, &ih, &ch, 3);
  if (rgb == nullptr) {
    std::cerr << "Не удалось прочитать PNG: " << path
              << " (ожидался 8-битный PNG без прозрачности)\n";
    return false;
  }
  w = iw;
  h = ih;
  gray.resize(static_cast<size_t>(w) * h);
  for (size_t i = 0; i < gray.size(); ++i) {
    const int r = rgb[3 * i];
    const int g = rgb[3 * i + 1];
    const int b = rgb[3 * i + 2];
    gray[i] = static_cast<uint8_t>((299 * r + 587 * g + 114 * b + 500) / 1000);
  }
  stbi_image_free(rgb);
  return true;
}

bool WriteGray(const std::string &path, int w, int h,
               const std::vector<uint8_t> &out) {
  if (stbi_write_png(path.c_str(), w, h, 1, out.data(), w) == 0) {
    std::cerr << "Не удалось записать PNG: " << path << "\n";
    return false;
  }
  return true;
}

// Разбор одного флага; i — позиция флага, сдвигается на значение.
// Код возврата: 0 — продолжать, 2 — ошибка, 3 — запрошен --help.
int ParseOneArg(int &i, int argc, char **argv, Options &opt) {
  const std::string flag = argv[i];
  if (flag == "--help") {
    return 3;
  }
  const bool need_value =
      (flag == "--input" || flag == "--output" || flag == "--mode" ||
       flag == "--tile-w" || flag == "--tile-h" || flag == "--repeat" ||
       flag == "--warmup");
  if (!need_value) {
    std::cerr << "Неизвестный аргумент: " << flag << "\n";
    return 2;
  }
  if (i + 1 >= argc) {
    std::cerr << flag << ": отсутствует значение\n";
    return 2;
  }
  const std::string value = argv[++i];
  if (flag == "--input") {
    opt.input = value;
    return 0;
  }
  if (flag == "--output") {
    opt.output = value;
    return 0;
  }
  if (flag == "--mode") {
    opt.mode = value;
    return 0;
  }
  int *target = flag == "--tile-w"
                    ? &opt.tile_w
                    : (flag == "--tile-h"
                           ? &opt.tile_h
                           : (flag == "--repeat" ? &opt.repeat : &opt.warmup));
  if (!ParseInt(value.c_str(), *target)) {
    std::cerr << flag << ": ожидалось целое число\n";
    return 2;
  }
  return 0;
}

// Имя режима входит в список восьми: global, global2..4, shared, shared2..4.
bool IsKnownMode(const std::string &mode) {
  return mode == "global" || mode == "global2" || mode == "global3" ||
         mode == "global4" || mode == "shared" || mode == "shared2" ||
         mode == "shared3" || mode == "shared4";
}

// Обязательные аргументы, имя режима и положительность repeat/warmup.
bool ValidateOptions(const Options &opt) {
  if (opt.input.empty() || opt.output.empty()) {
    std::cerr << "Обязательны --input и --output (--help покажет справку)\n";
    return false;
  }
  if (!IsKnownMode(opt.mode)) {
    std::cerr << "--mode: ожидалось global, global2, global3, global4, "
                 "shared, shared2, shared3 или shared4\n";
    return false;
  }
  if (opt.repeat < 1 || opt.warmup < 1) {
    std::cerr << "--repeat/--warmup: ожидалось положительное число\n";
    return false;
  }
  return true;
}

// Конфигурация тайла по умолчанию для печати block/grid: global2 и global
// тайлов не используют и печатают фиксированную конфигурацию; у tiled-режимов
// без явного --tile-w подставляется дефолт метода.
void ApplyTileDefaults(Options &opt) {
  if (opt.mode == "global2") {
    // тайлов нет; блок 32×16 потоков закрывает 64×32 выходов
    opt.tile_w = 64;
    opt.tile_h = 32;
    return;
  }
  if (opt.mode == "global") {
    opt.tile_w = 32;
    opt.tile_h = 8;
    return;
  }
  if (opt.tile_w >= 0) {
    return;
  }
  if (opt.mode == "shared") {
    opt.tile_w = 32;
    opt.tile_h = 8;
  } else if (opt.mode == "shared2") {
    opt.tile_w = 64;
    opt.tile_h = 16;
  } else if (opt.mode == "global3" || opt.mode == "shared3") {
    // тайлов нет; блок 32×8 закрывает 32 колонки и 8*8=64 строки
    opt.tile_w = 32;
    opt.tile_h = 64;
  } else if (opt.mode == "global4" || opt.mode == "shared4") {
    // тайлов нет; блок 32×8 закрывает 2*32=64 колонки и 8*8=64 строки
    opt.tile_w = 64;
    opt.tile_h = 64;
  }
}

// Не-global режимы должны получить положительный тайл (явный или дефолтный).
bool ValidateTile(const Options &opt) {
  if (opt.mode != "global" && (opt.tile_w < 1 || opt.tile_h < 1)) {
    std::cerr << "Для shared-режимов --tile-w и --tile-h должны быть "
                 "положительными\n";
    return false;
  }
  return true;
}

// Валидация разобранных опций и подстановка значений по умолчанию.
int FinalizeOptions(Options &opt) {
  if (!ValidateOptions(opt)) {
    return 2;
  }
  ApplyTileDefaults(opt);
  if (!ValidateTile(opt)) {
    return 2;
  }
  return 0;
}

// Разбор аргументов. Код возврата: 0 — ок, 2 — неверные аргументы,
// 3 — запрошен --help.
int ParseArgs(int argc, char **argv, Options &opt) {
  for (int i = 1; i < argc; ++i) {
    const int rc = ParseOneArg(i, argc, argv, opt);
    if (rc != 0) {
      return rc;
    }
  }
  return FinalizeOptions(opt);
}

// Пара событий CUDA: создание и удаление — в конструкторе/деструкторе, чтобы
// проверки не умножались в функциях-пользователях.
class EventTimer {
 public:
  EventTimer() {
    CUDA_CHECK_VOID(cudaEventCreate(&ev0));
    CUDA_CHECK_VOID(cudaEventCreate(&ev1));
  }
  ~EventTimer() {
    CUDA_CHECK_VOID(cudaEventDestroy(ev1));
    CUDA_CHECK_VOID(cudaEventDestroy(ev0));
  }
  EventTimer(const EventTimer &) = delete;
  EventTimer &operator=(const EventTimer &) = delete;

  void Start() { CUDA_CHECK_VOID(cudaEventRecord(ev0)); }

  // Ставит конечное событие, ждёт его и возвращает время между событиями, мс.
  float Stop() {
    CUDA_CHECK_R(cudaEventRecord(ev1), 0.0f);
    CUDA_CHECK_R(cudaEventSynchronize(ev1), 0.0f);
    float ms = 0.0f;
    CUDA_CHECK_R(cudaEventElapsedTime(&ms, ev0, ev1), 0.0f);
    return ms;
  }

  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
};

// Device-буфер: cudaMalloc в конструкторе, cudaFree в деструкторе.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t n) { CUDA_CHECK_VOID(cudaMalloc(&ptr_, n)); }
  ~DeviceBuffer() { CUDA_CHECK_VOID(cudaFree(ptr_)); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  uint8_t *Get() const { return ptr_; }

 private:
  uint8_t *ptr_ = nullptr;
};

// H2D-копия с замером через события CUDA. Код возврата: 0 — ок, 1 — CUDA.
int UploadGray(const uint8_t *gray, size_t n, uint8_t *d_in, float &h2d_ms) {
  EventTimer timer;
  timer.Start();
  CUDA_CHECK(cudaMemcpyAsync(d_in, gray, n, cudaMemcpyHostToDevice));
  h2d_ms = timer.Stop();
  return 0;
}

// Прогрев: прогревочные запуски ядра и синхронизация. Код возврата: 0 — ок,
// 1 — CUDA, 2 — LaunchSobel отверг режим/тайл.
int RunWarmup(const Options &opt, int w, int h, uint8_t *d_in, uint8_t *d_out) {
  for (int i = 0; i < opt.warmup; ++i) {
    if (!LaunchSobel(opt.mode.c_str(), opt.tile_w, opt.tile_h, w, h, d_in,
                     d_out, nullptr)) {
      std::cerr << "LaunchSobel: неверный режим/конфигурация тайла или ошибка "
                   "запуска\n";
      return 2;
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  return 0;
}

// Замеры ядра: повторные запуски, время каждого — через EventTimer; в
// kernel_ms — времена всех замеров. Код возврата: 0 — ок, 1 — CUDA или ошибка
// запуска ядра.
int RunRepeated(const Options &opt, int w, int h, uint8_t *d_in, uint8_t *d_out,
                std::vector<float> &kernel_ms) {
  kernel_ms.reserve(static_cast<size_t>(opt.repeat));
  for (int r = 0; r < opt.repeat; ++r) {
    EventTimer timer;
    timer.Start();
    if (!LaunchSobel(opt.mode.c_str(), opt.tile_w, opt.tile_h, w, h, d_in,
                     d_out, nullptr)) {
      std::cerr << "LaunchSobel: ошибка запуска ядра\n";
      return 1;
    }
    kernel_ms.push_back(timer.Stop());
  }
  return 0;
}

// Прогрев и repeat-замеры ядра; в kernel_ms — времена всех замеров.
// Код возврата: 0 — ок, 1 — CUDA, 2 — LaunchSobel отверг режим/тайл.
int RunKernelTimings(const Options &opt, int w, int h, uint8_t *d_in,
                     uint8_t *d_out, std::vector<float> &kernel_ms) {
  const int rc_warmup = RunWarmup(opt, w, h, d_in, d_out);
  if (rc_warmup != 0) {
    return rc_warmup;
  }
  return RunRepeated(opt, w, h, d_in, d_out, kernel_ms);
}

// D2H-копия с замером через события CUDA. Код возврата: 0 — ок, 1 — CUDA.
int DownloadGray(const uint8_t *d_out, size_t n, uint8_t *out, float &d2h_ms) {
  EventTimer timer;
  timer.Start();
  CUDA_CHECK(cudaMemcpyAsync(out, d_out, n, cudaMemcpyDeviceToHost));
  d2h_ms = timer.Stop();
  return 0;
}

// H2D, прогрев, замер ядра и D2H; таймеры — события CUDA.
// Код возврата: 0 — ок, 1 — ошибка CUDA, 2 — LaunchSobel отверг режим/тайл.
int TransferAndRun(const Options &opt, int w, int h,
                   const std::vector<uint8_t> &gray, std::vector<uint8_t> &out,
                   float &h2d_ms, float &d2h_ms,
                   std::vector<float> &kernel_ms) {
  const size_t n = static_cast<size_t>(w) * h;
  DeviceBuffer in(n);
  DeviceBuffer out_buf(n);

  const int rc = UploadGray(gray.data(), n, in.Get(), h2d_ms);
  if (rc != 0) {
    return rc;
  }
  out.resize(n);
  const int rc_kernel =
      RunKernelTimings(opt, w, h, in.Get(), out_buf.Get(), kernel_ms);
  const int rc_d2h = DownloadGray(out_buf.Get(), n, out.data(), d2h_ms);
  if (rc_kernel != 0) {
    return rc_kernel;
  }
  return rc_d2h;
}

// Чтение+grayscale с замером времени этапа; ms — время, мс.
bool LoadGrayTimed(const std::string &path, int &w, int &h,
                   std::vector<uint8_t> &gray, float &ms) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = LoadGray(path, w, h, gray);
  const auto t1 = std::chrono::steady_clock::now();
  ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
  return ok;
}

// Запись PNG с замером времени этапа; ms — время, мс.
bool WriteGrayTimed(const std::string &path, int w, int h,
                    const std::vector<uint8_t> &out, float &ms) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = WriteGray(path, w, h, out);
  const auto t1 = std::chrono::steady_clock::now();
  ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
  return ok;
}

// Печать конфигурации запуска: блок и сетка по режиму и тайлу.
void PrintConfig(int w, int h, const Options &opt) {
  // Блок из tile/block-размеров режима: global — 32×8; global2/shared2 —
  // tile/2 по обеим осям; shared — блок = тайл.
  int block_x = 32;
  int block_y = 8;
  if (opt.mode == "global2" || opt.mode == "shared2") {
    block_x = opt.tile_w / 2;
    block_y = opt.tile_h / 2;
  } else if (opt.mode == "shared") {
    block_x = opt.tile_w;
    block_y = opt.tile_h;
  }
  const int grid_x = (w + opt.tile_w - 1) / opt.tile_w;
  const int grid_y = (h + opt.tile_h - 1) / opt.tile_h;
  std::cout << "w=" << w << " h=" << h << " mode=" << opt.mode
            << " tile=" << opt.tile_w << "x" << opt.tile_h
            << " block=" << block_x << "x" << block_y << " grid=" << grid_x
            << "x" << grid_y << "\n";
}

// Полный цикл: чтение+grayscale, GPU-часть, запись PNG, печать замеров.
// Код возврата совпадает с контрактом: 0/1/2.
int RunFilter(const Options &opt) {
  int w = 0;
  int h = 0;
  std::vector<uint8_t> gray;
  float read_ms = 0.0f;
  if (!LoadGrayTimed(opt.input, w, h, gray, read_ms)) {
    return 2;  // нечитаемый вход — неверные входные данные
  }

  float h2d_ms = 0.0f;
  float d2h_ms = 0.0f;
  std::vector<float> kernel_ms;
  std::vector<uint8_t> out;
  const int rc =
      TransferAndRun(opt, w, h, gray, out, h2d_ms, d2h_ms, kernel_ms);
  if (rc != 0) {
    return rc;
  }

  float write_ms = 0.0f;
  if (!WriteGrayTimed(opt.output, w, h, out, write_ms)) {
    return 1;
  }

  PrintConfig(w, h, opt);
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "read+grayscale: " << read_ms << " ms\n";
  std::cout << "h2d: " << h2d_ms << " ms\n";
  std::cout << "kernel: " << MedianOf(kernel_ms) << " ms (медиана из "
            << opt.repeat << ")\n";
  std::cout << "d2h: " << d2h_ms << " ms\n";
  std::cout << "write: " << write_ms << " ms\n";
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  const int parsed = ParseArgs(argc, argv, opt);
  if (parsed == 3) {
    PrintHelp();
    return 0;
  }
  if (parsed != 0) {
    return parsed;
  }
  return RunFilter(opt);
}
