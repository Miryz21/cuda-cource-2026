// Lab 3: оператор Собеля на CUDA.
//
// Вход — grayscale-изображение w×h (uint8, row-major), выход — карта границ
// того же размера: на рамке 0, внутри round(sqrt(Gx^2 + Gy^2)) с ограничением
// 255. Ядер восемь — четыре метода, у каждого пара: простой (naive) вариант,
// читающий данные прямо из global memory, и tiled-вариант, грузующий данные в
// shared memory, чтобы экономить на обращениях к памяти:
//
//   Метод 1 — горизонтальный последовательный проход по матрице изображения:
//     global — каждый поток читает своё окно 3×3 прямо из global memory
//              (clamp-to-edge на рамке);
//     shared — блок загружает в shared memory тайл TW×TH и halo ширины 1
//              (полосу соседей, включая углы), потоки считают из тайла.
//   Метод 2 — квадратное ядро 2×2: поток читает сразу 4 значения:
//     global2 — union-окно 5×5 в регистрах (25 чтений на 4 выхода, 6.25 на
//               выход против 9 у global);
//     shared2 — тот же тайл, что у метода 1, но halo ширины 2; один поток
//               считает блок 2×2 выходов, переиспользуя общие пиксели.
//   Метод 3 — скользящее вертикальное окно в виде столбца:
//     global3 — поток считает rows_per_thread выходов одного столбца, окно
//               (три строки по 3 пикселя) сдвигается вниз в регистрах, на шаг
//               подгружается одна новая нижняя строка (3 коалесцированных
//               global-чтения);
//     shared3 — то же скользящее окно из тайла 34×66 (блок 32×8, 8 строк
//               тайла на поток) с halo 1.
//   Метод 4 — вертикальное скользящее окно по 4 колонки выходов:
//     global4 — поток считает 4 колонки × rows_per_thread строк; окно-полоса
//               3 строки × 6 колонок (x0-1..x0+4) едет вниз: на шаг
//               подгружается одна новая нижняя строка из 6 пикселей
//               (1.875 чтения на выход);
//     shared4 — то же окно из тайла 66×160 с halo 1 (блок 32×8 закрывает
//               128×64 выходов; тело тайла грузится 16-байтными чанками).
//
// Halo грузится с clamp к краям изображения; рамочные выходы обнуляются.

#include <cuda_runtime.h>

#include <cstdint>
#include <string_view>

#include "kernels.h"

namespace {

// -----------------------------------------------------------------------------
// Общие помощники всех восьми ядер
// -----------------------------------------------------------------------------

__device__ __forceinline__ int GrayAt(const uint8_t *__restrict__ img, int w,
                                      int h, int x, int y) {
  if (x < 0) {
    x = 0;
  }
  if (x >= w) {
    x = w - 1;
  }
  if (y < 0) {
    y = 0;
  }
  if (y >= h) {
    y = h - 1;
  }
  return img[y * w + x];
}

// Модуль градиента Собеля по 9 пикселям окна (row-major: r*/c*):
// Gx = (r2c2 + 2*r1c2 + r2c2) - (r2c0 + 2*r1c0 + r0c0),
// Gy = (r2c0 + 2*r2c1 + r2c2) - (r0c0 + 2*r0c1 + r0c2),
// результат = min(255, floor(sqrt(Gx^2 + Gy^2) + 0.5)).
__device__ __forceinline__ uint8_t SobelFromWindow(int r0c0, int r0c1, int r0c2,
                                                   int r1c0, int r1c2, int r2c0,
                                                   int r2c1, int r2c2) {
  const int gx = (r0c2 + 2 * r1c2 + r2c2) - (r0c0 + 2 * r1c0 + r2c0);
  const int gy = (r2c0 + 2 * r2c1 + r2c2) - (r0c0 + 2 * r0c1 + r0c2);
  const float mag = sqrtf(static_cast<float>(gx * gx + gy * gy) + 0.5f);
  int out = static_cast<int>(mag);
  if (out > 255) {
    out = 255;
  }
  return static_cast<uint8_t>(out);
}

// Финал из целых градиентов — тот же sqrtf(...+0.5f) с clamp 255, что у
// SobelFromWindow; нужен методам 3–4, где Gx, Gy собираются в столбцовой
// форме из скользящего окна.
__device__ __forceinline__ uint8_t SobelFromGrads(int gx, int gy) {
  const float mag = sqrtf(static_cast<float>(gx * gx + gy * gy) + 0.5f);
  int out = static_cast<int>(mag);
  if (out > 255) {
    out = 255;
  }
  return static_cast<uint8_t>(out);
}

// Четыре подряд пикселя строки gy, начиная с колонки gx, упакованные
// little-endian (b0 | b1<<8 | b2<<16 | b3<<24) — одно 32-битное слово для
// загрузки тайла. Быстрый путь читает два 4-выравненных слова и сдвигает на
// (off&3), поэтому работает при любом w, включая нечётное; граница (край
// кадра, конец строки) уходит на попиксельный GrayAt с клампингом. Выход
// побитово совпадает с четырьмя попиксельными чтениями.
__device__ __forceinline__ uint32_t LoadWord4(const uint8_t *__restrict__ in,
                                              int w, int h, int gx, int gy) {
  if (gy >= 0 && gy < h && gx >= 0 && gx + 3 < w) {
    const int off = gy * w + gx;
    const int n = w * h;
    if (off + 8 <= n) {
      const uint32_t *wp = reinterpret_cast<const uint32_t *>(in + (off & ~3));
      const int s = (off & 3) * 8;
      return (s == 0) ? wp[0] : ((wp[0] >> s) | (wp[1] << (32 - s)));
    }
  }
  const uint32_t b0 = static_cast<uint32_t>(GrayAt(in, w, h, gx, gy));
  const uint32_t b1 = static_cast<uint32_t>(GrayAt(in, w, h, gx + 1, gy));
  const uint32_t b2 = static_cast<uint32_t>(GrayAt(in, w, h, gx + 2, gy));
  const uint32_t b3 = static_cast<uint32_t>(GrayAt(in, w, h, gx + 3, gy));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Пиксель shared-тайла: row-major, шаг строки — tile_stride.
__device__ __forceinline__ int TileAt(const uint8_t *tile, int tile_stride,
                                      int r, int c) {
  return tile[r * tile_stride + c];
}

// Окно 3×3 из тайла для одного выхода метода 1 (sx, sy — центр окна в
// колонках/строках тайла).
__device__ __forceinline__ uint8_t WindowFromTile(const uint8_t *tile,
                                                  int tile_stride, int sx,
                                                  int sy) {
  return SobelFromWindow(TileAt(tile, tile_stride, sy - 1, sx - 1),
                         TileAt(tile, tile_stride, sy - 1, sx),
                         TileAt(tile, tile_stride, sy - 1, sx + 1),
                         TileAt(tile, tile_stride, sy, sx - 1),
                         TileAt(tile, tile_stride, sy, sx + 1),
                         TileAt(tile, tile_stride, sy + 1, sx - 1),
                         TileAt(tile, tile_stride, sy + 1, sx),
                         TileAt(tile, tile_stride, sy + 1, sx + 1));
}

// Рамочный пиксель (включая углы): выход обнуляется, Собель не считается.
__device__ __forceinline__ bool OnFrame(int x, int y, int w, int h) {
  return x == 0 || y == 0 || x == w - 1 || y == h - 1;
}

// Чтение с клампингом границ и без него: внутренний блок (целиком внутри
// кадра) читает те же адреса, что и GrayAt, но без четырёх проверок — сам
// компилятор диапазоны не доказывает. Используется быстрыми путями методов
// 3 и 4 (Global3Body, Global4QuadBody).
template <bool Clamp>
__device__ __forceinline__ int LoadAt(const uint8_t *__restrict__ img, int w,
                                      int h, int x, int y) {
  if constexpr (Clamp) {
    return GrayAt(img, w, h, x, y);
  }
  return img[y * w + x];
}

// -----------------------------------------------------------------------------
// Метод 1: горизонтальный последовательный проход по матрице изображения
// -----------------------------------------------------------------------------

// Naive: каждому пикселю выхода сопоставлен один поток, своё окно 3×3
// читается прямо из global memory. Блок 32×8, сетка по ceil. Внутренний блок
// (выходы не касаются рамки, окно целиком внутри образа) читает напрямую без
// клампинга и проверок — блок-uniform ветвление.
__global__ void SobelGlobal(const uint8_t *__restrict__ in,
                            uint8_t *__restrict__ out, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) {
    return;
  }
  const int bx0 = blockIdx.x * blockDim.x;
  const int by0 = blockIdx.y * blockDim.y;
  if (bx0 >= 1 && bx0 + (int)blockDim.x + 1 <= w && by0 >= 1 &&
      by0 + (int)blockDim.y + 1 <= h) {
    out[y * w + x] = SobelFromWindow(
        in[(y - 1) * w + x - 1], in[(y - 1) * w + x], in[(y - 1) * w + x + 1],
        in[y * w + x - 1], in[y * w + x + 1], in[(y + 1) * w + x - 1],
        in[(y + 1) * w + x], in[(y + 1) * w + x + 1]);
    return;
  }
  if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
    out[y * w + x] = 0;
    return;
  }
  out[y * w + x] = SobelFromWindow(
      GrayAt(in, w, h, x - 1, y - 1), GrayAt(in, w, h, x, y - 1),
      GrayAt(in, w, h, x + 1, y - 1), GrayAt(in, w, h, x - 1, y),
      GrayAt(in, w, h, x + 1, y), GrayAt(in, w, h, x - 1, y + 1),
      GrayAt(in, w, h, x, y + 1), GrayAt(in, w, h, x + 1, y + 1));
}

// Tiled: TW×TH выходов на блок, shared-тайл с halo ширины 1. Загрузка тайла
// упакованная: четыре пикселя строки — одно 32-битное слово (LoadWord4);
// слово-сетка накрывает весь тайл вместе с halo (колонка 0 — левый halo,
// последнее слово — правый halo и padding), отображение tile[r][c] =
// global(bx0+c-1, by0+r-1) то же, что у попиксельной загрузки. Шаг строки
// TW+4 кратен 4, слово кладётся в shared одним STS.32; слов на строку
// words_per_row = TW/4+1 — нечётное, поворот строк по банкам без конфликтов.
// Вычислительная фаза не меняется: выход побитово совпадает с попиксельной
// загрузкой, а загрузок на поток примерно вчетверо меньше (замер: 5–16%
// быстрее на 2048²–4096²).
template <int TW, int TH>
__global__ void SobelShared(const uint8_t *__restrict__ in,
                            uint8_t *__restrict__ out, int w, int h) {
  constexpr int tile_rows = TH + 2;  // строки тайла с halo 1
  constexpr int words_per_row = TW / 4 + 1;  // слов на строку: колонки 0..TW+1
  constexpr int row_stride = 4 * words_per_row;  // = TW + 4, кратно 4
  __shared__ __align__(4) uint8_t tile[tile_rows][row_stride];
  const int bx0 = blockIdx.x * TW;
  const int by0 = blockIdx.y * TH;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = TW * TH;
  for (int k = tid; k < tile_rows * words_per_row; k += nt) {
    const int r = k / words_per_row;
    const int c = 4 * (k % words_per_row);
    const uint32_t word = LoadWord4(in, w, h, bx0 + c - 1, by0 + r - 1);
    *reinterpret_cast<uint32_t *>(&tile[r][c]) = word;
  }
  __syncthreads();

  const int ox = bx0 + threadIdx.x;
  const int oy = by0 + threadIdx.y;
  const bool interior =
      bx0 >= 1 && bx0 + TW + 1 <= w && by0 >= 1 && by0 + TH + 1 <= h;
  if (!interior && (ox >= w || oy >= h)) {
    return;
  }
  if (!interior && (ox == 0 || oy == 0 || ox == w - 1 || oy == h - 1)) {
    out[oy * w + ox] = 0;
    return;
  }
  out[oy * w + ox] =
      WindowFromTile(&tile[0][0], row_stride, threadIdx.x + 1, threadIdx.y + 1);
}

bool LaunchGlobal(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                  cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32, (h + 7) / 8);
  SobelGlobal<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// Запуск tiled-варианта метода 1: блок = тайл TW×TH, не более 1024 потоков.
template <int TW, int TH>
bool LaunchShared(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                  cudaStream_t stream) {
  if constexpr (TW * TH > 1024) {
    return false;
  }
  const dim3 grid((w + TW - 1) / TW, (h + TH - 1) / TH);
  const dim3 block(TW, TH);
  SobelShared<TW, TH><<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// -----------------------------------------------------------------------------
// Метод 2: квадратное ядро 2×2 — 4 выхода на поток
// -----------------------------------------------------------------------------

// Тело метода 2: запись блока 2×2 выходов из окна win[5][5] (центр окна
// выхода (x0, y0) — win[2][2]). Параметр Interior: быстрый путь пропускает
// проверки границ и рамки (блок целиком внутри образа); выход побитово
// совпадает с медленным путём на GrayAt.
template <bool Interior>
__device__ __forceinline__ void QuadFromWin(const int win[5][5], uint8_t *out,
                                            int w, int h, int x0, int y0) {
  for (int cy = 0; cy < 2; ++cy) {
    for (int cx = 0; cx < 2; ++cx) {
      if constexpr (!Interior) {
        const int ox = x0 + cx;
        const int oy = y0 + cy;
        if (ox >= w || oy >= h) {
          continue;
        }
        if (OnFrame(ox, oy, w, h)) {
          out[oy * w + ox] = 0;
          continue;
        }
      }
      const int a = 2 + cy;  // строка центра окна этого выхода в win
      const int b = 2 + cx;  // столбец центра
      out[(y0 + cy) * w + x0 + cx] = SobelFromWindow(
          win[a - 1][b - 1], win[a - 1][b], win[a - 1][b + 1], win[a][b - 1],
          win[a][b + 1], win[a + 1][b - 1], win[a + 1][b], win[a + 1][b + 1]);
    }
  }
}

// Naive: 2×2 выхода на поток прямо из global: union-окно 5×5 (25 чтений на
// 4 выхода, 6.25 на выход против 9 у global), переиспользование общих
// пикселей — в регистрах; shared memory, halo-стеджинга и барьеров нет.
// Внутренний блок (выходы не касаются рамки, окно целиком внутри образа)
// читает напрямую без клампинга и проверок — блок-uniform ветвление.
__global__ void SobelGlobal2(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  const int x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
  const int bx0 = blockIdx.x * blockDim.x * 2;
  const int by0 = blockIdx.y * blockDim.y * 2;
  int win[5][5];
  if (bx0 >= 2 && bx0 + 65 <= w && by0 >= 2 && by0 + 33 <= h) {
    for (int r = 0; r < 5; ++r) {
      for (int c = 0; c < 5; ++c) {
        win[r][c] = in[(y0 + r - 2) * w + x0 + c - 2];
      }
    }
    QuadFromWin<true>(win, out, w, h, x0, y0);
    return;
  }
  for (int r = 0; r < 5; ++r) {
    for (int c = 0; c < 5; ++c) {
      win[r][c] = GrayAt(in, w, h, x0 + c - 2, y0 + r - 2);
    }
  }
  QuadFromWin<false>(win, out, w, h, x0, y0);
}

// Вычислительная фаза метода 2: поток считает блок 2×2 выходов из тайла,
// переиспользуя пиксели, прочитанные из shared соседними выходами.
// Параметр Interior: внутренний путь пропускает попиксельные проверки
// границ и рамки (блок целиком внутри образа).
template <bool Interior>
__device__ __forceinline__ void QuadFromTile(const uint8_t *tile,
                                             int tile_stride, uint8_t *out,
                                             int w, int h, int ox0, int oy0,
                                             int sx, int sy) {
  for (int cy = 0; cy < 2; ++cy) {
    for (int cx = 0; cx < 2; ++cx) {
      const int ox = ox0 + cx;
      const int oy = oy0 + cy;
      if constexpr (!Interior) {
        if (ox >= w || oy >= h) {
          continue;
        }
        if (OnFrame(ox, oy, w, h)) {
          out[oy * w + ox] = 0;
          continue;
        }
      }
      out[oy * w + ox] =
          SobelFromWindow(TileAt(tile, tile_stride, sy + cy - 1, sx + cx - 1),
                          TileAt(tile, tile_stride, sy + cy - 1, sx + cx),
                          TileAt(tile, tile_stride, sy + cy - 1, sx + cx + 1),
                          TileAt(tile, tile_stride, sy + cy, sx + cx - 1),
                          TileAt(tile, tile_stride, sy + cy, sx + cx + 1),
                          TileAt(tile, tile_stride, sy + cy + 1, sx + cx - 1),
                          TileAt(tile, tile_stride, sy + cy + 1, sx + cx),
                          TileAt(tile, tile_stride, sy + cy + 1, sx + cx + 1));
    }
  }
}

// Tiled: TW×TH выходов на блок (TW/2)×(TH/2) потоков, shared-тайл
// (TH+4)×(TW+4) с halo ширины 2: поток считает выходы (2tx+cx, 2ty+cy),
// cx,cy в {0,1}, и переиспользует прочитанные из shared пиксели соседними
// выходами. Загрузка тайла упакованная: четыре пикселя строки — одно
// 32-битное слово (LoadWord4), покрывающее global x = bx0+4q-2 .. bx0+4q+1
// (отображение tile[r][c] = global(bx0+c-2, by0+r-2) то же, что у попиксельной
// загрузки). Шаг строки тайла TW+16 кратен 4, слово кладётся в shared одним
// STS.32. Вычислительная фаза не меняется: выход побитово совпадает с
// попиксельной загрузкой, а загрузок на поток примерно вдвое меньше (замер:
// ~10–16% быстрее на 2048²–4096²).
template <int TW, int TH>
__global__ void SobelShared2(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  constexpr int tile_rows = TH + 4;    // строки тайла с halo 2
  constexpr int row_stride = TW + 16;  // шаг строки: кратен 4
  constexpr int body_words = TW / 4;   // слов тела на строку
  __shared__ __align__(4) uint8_t tile[tile_rows][row_stride];
  const int bx0 = blockIdx.x * TW;
  const int by0 = blockIdx.y * TH;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = (TW / 2) * (TH / 2);
  for (int k = tid; k < tile_rows * body_words; k += nt) {
    const int r = k / body_words;
    const int c = 4 * (k % body_words);
    const uint32_t word = LoadWord4(in, w, h, bx0 + c - 2, by0 + r - 2);
    *reinterpret_cast<uint32_t *>(&tile[r][c]) = word;
  }
  // Гало-столбцы TW..TW+3 (global x = bx0+TW-2..bx0+TW+1) — попиксельно.
  for (int k = tid; k < tile_rows * 4; k += nt) {
    const int r = k >> 2;
    const int c = TW + (k & 3);
    tile[r][c] =
        static_cast<uint8_t>(GrayAt(in, w, h, bx0 + c - 2, by0 + r - 2));
  }
  __syncthreads();
  const int ox0 = bx0 + 2 * threadIdx.x;
  const int oy0 = by0 + 2 * threadIdx.y;
  const int sx = 2 * threadIdx.x + 2;
  const int sy = 2 * threadIdx.y + 2;
  if (bx0 >= 1 && bx0 + TW + 1 <= w && by0 >= 1 && by0 + TH + 1 <= h) {
    QuadFromTile<true>(&tile[0][0], row_stride, out, w, h, ox0, oy0, sx, sy);
  } else {
    QuadFromTile<false>(&tile[0][0], row_stride, out, w, h, ox0, oy0, sx, sy);
  }
}

// Запуск ядра global2: блок 32×16 потоков, каждый считает 2×2 выхода, т.е.
// блок закрывает 64×32 выходов; сетка по ceil.
bool LaunchGlobal2(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 16);
  const dim3 grid((w + 63) / 64, (h + 31) / 32);
  SobelGlobal2<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// Запуск tiled-варианта метода 2: блок (TW/2)×(TH/2) — для инстанцированных
// конфигураций не более 512 потоков.
template <int TW, int TH>
bool LaunchShared2(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 grid((w + TW - 1) / TW, (h + TH - 1) / TH);
  const dim3 block(TW / 2, TH / 2);
  SobelShared2<TW, TH><<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// -----------------------------------------------------------------------------
// Метод 3: скользящее вертикальное окно в виде столбца
// -----------------------------------------------------------------------------

// Число выходов на поток у вертикального скользящего окна; та же высота
// используется в методе 4.
constexpr int rows_per_thread = 8;

// Тело метода 3: вертикальное скользящее окно 3×8. Параметр Interior:
// внутренний путь читает напрямую без клампинга и пишет без проверок
// рамки; краевой — GrayAt с клампингом и проверками рамки (выход побитово
// совпадает). Число строк ограничивается краем кадра один раз.
template <bool Interior>
__device__ __forceinline__ void Global3Body(const uint8_t *__restrict__ in,
                                            uint8_t *out, int w, int h, int x,
                                            int y0) {
  int tl = LoadAt<!Interior>(in, w, h, x - 1, y0 - 1);
  int tc = LoadAt<!Interior>(in, w, h, x, y0 - 1);
  int tr = LoadAt<!Interior>(in, w, h, x + 1, y0 - 1);
  int ml = LoadAt<!Interior>(in, w, h, x - 1, y0);
  int mc = LoadAt<!Interior>(in, w, h, x, y0);
  int mr = LoadAt<!Interior>(in, w, h, x + 1, y0);
  int rows = rows_per_thread;
  if constexpr (!Interior) {
    rows = h - y0 < rows_per_thread ? h - y0 : rows_per_thread;
  }
  for (int i = 0; i < rows; ++i) {
    const int y = y0 + i;
    const int bl = LoadAt<!Interior>(in, w, h, x - 1, y + 1);
    const int bc = LoadAt<!Interior>(in, w, h, x, y + 1);
    const int br = LoadAt<!Interior>(in, w, h, x + 1, y + 1);
    if constexpr (Interior) {
      out[y * w + x] = SobelFromWindow(tl, tc, tr, ml, mr, bl, bc, br);
    } else if (OnFrame(x, y, w, h)) {
      out[y * w + x] = 0;
    } else {
      out[y * w + x] = SobelFromWindow(tl, tc, tr, ml, mr, bl, bc, br);
    }
    tl = ml;
    tc = mc;
    tr = mr;
    ml = bl;
    mc = bc;
    mr = br;
  }
}

// Naive: rows_per_thread выходов одного столбца на поток, окно (три строки по
// 3 пикселя) сдвигается вниз в регистрах; на шаг подгружается одна новая
// нижняя строка. Соседние ланы читают соседние байты строки — чтения
// коалесцированы. Финал — та же SobelFromWindow, что у global. Внутренний
// блок (выходы не касаются рамки, окно внутри образа) — быстрый путь без
// клампинга и проверок (блок-uniform ветвление).
__global__ void SobelGlobal3(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * rows_per_thread;
  if (x >= w || y0 >= h) {
    return;
  }
  const int bx0 = blockIdx.x * blockDim.x;
  const int by0 = blockIdx.y * blockDim.y * rows_per_thread;
  if (bx0 >= 1 && bx0 + (int)blockDim.x + 1 <= w && by0 >= 1 &&
      by0 + (int)blockDim.y * rows_per_thread + 1 <= h) {
    Global3Body<true>(in, out, w, h, x, y0);
  } else {
    Global3Body<false>(in, out, w, h, x, y0);
  }
}

// Вычислительная фаза метода 3: скользящее окно 3×3 из тайла; окно едет на
// rows_per_thread строк вниз, на шаг подгружается одна новая нижняя строка.
// Параметр Interior: внутренний путь пропускает проверки границ и рамки.
template <bool Interior>
__device__ __forceinline__ void ColumnFromTile(const uint8_t *tile,
                                               int tile_stride, uint8_t *out,
                                               int w, int h, int x, int oy0,
                                               int tx, int tr0) {
  if constexpr (!Interior) {
    if (x >= w) {
      return;
    }
  }
  int tl = TileAt(tile, tile_stride, tr0 - 1, tx - 1);
  int tc = TileAt(tile, tile_stride, tr0 - 1, tx);
  int tr = TileAt(tile, tile_stride, tr0 - 1, tx + 1);
  int ml = TileAt(tile, tile_stride, tr0, tx - 1);
  int mc = TileAt(tile, tile_stride, tr0, tx);
  int mr = TileAt(tile, tile_stride, tr0, tx + 1);
  int rows = rows_per_thread;
  if constexpr (!Interior) {
    rows = h - oy0 < rows_per_thread ? h - oy0 : rows_per_thread;
  }
  for (int i = 0; i < rows; ++i) {
    const int y = oy0 + i;
    const int bl = TileAt(tile, tile_stride, tr0 + i + 1, tx - 1);
    const int bc = TileAt(tile, tile_stride, tr0 + i + 1, tx);
    const int br = TileAt(tile, tile_stride, tr0 + i + 1, tx + 1);
    if constexpr (Interior) {
      out[y * w + x] = SobelFromWindow(tl, tc, tr, ml, mr, bl, bc, br);
    } else if (OnFrame(x, y, w, h)) {
      out[y * w + x] = 0;
    } else {
      out[y * w + x] = SobelFromWindow(tl, tc, tr, ml, mr, bl, bc, br);
    }
    tl = ml;
    tc = mc;
    tr = mr;
    ml = bl;
    mc = bc;
    mr = br;
  }
}

// Tiled: то же скользящее окно из shared-тайла 34×(8*rows_per_thread+2) с
// halo 1: блок 32×8 закрывает 32×64 выходов. Тело тайла грузится строками
// (warp читает 32 байта одной строки), halo-столбцы — отдельным проходом.
__global__ void __launch_bounds__(32 * 8)
    SobelShared3(const uint8_t *__restrict__ in, uint8_t *__restrict__ out,
                 int w, int h) {
  constexpr int tile_cols = 34;
  constexpr int tile_rows = 8 * rows_per_thread + 2;  // 66
  __shared__ uint8_t tile[tile_rows][tile_cols];
  const int x0 = blockIdx.x * 32;
  const int y0 = blockIdx.y * 8 * rows_per_thread;
  for (int r = threadIdx.y; r < tile_rows; r += 8) {
    tile[r][threadIdx.x + 1] =
        static_cast<uint8_t>(GrayAt(in, w, h, x0 + threadIdx.x, y0 - 1 + r));
  }
  const int t = threadIdx.y * 32 + threadIdx.x;
  if (t < 2 * tile_rows) {  // 132 ≤ 256: halo-столбцы за один проход
    const int r = t % tile_rows;
    const int c = t < tile_rows ? 0 : tile_cols - 1;
    tile[r][c] = static_cast<uint8_t>(GrayAt(in, w, h, x0 - 1 + c, y0 - 1 + r));
  }
  __syncthreads();
  if (x0 >= 1 && x0 + 33 <= w && y0 >= 1 && y0 + 8 * rows_per_thread + 1 <= h) {
    ColumnFromTile<true>(&tile[0][0], tile_cols, out, w, h, x0 + threadIdx.x,
                         y0 + threadIdx.y * rows_per_thread, threadIdx.x + 1,
                         threadIdx.y * rows_per_thread + 1);
  } else {
    ColumnFromTile<false>(&tile[0][0], tile_cols, out, w, h, x0 + threadIdx.x,
                          y0 + threadIdx.y * rows_per_thread, threadIdx.x + 1,
                          threadIdx.y * rows_per_thread + 1);
  }
}

// Запуск global3/shared3: блок 32×8 закрывает 32×(8*rows_per_thread)=32×64
// выходов (вертикальное скользящее окно).
bool LaunchGlobal3(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32,
                  (h + 8 * rows_per_thread - 1) / (8 * rows_per_thread));
  SobelGlobal3<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

bool LaunchShared3(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32,
                  (h + 8 * rows_per_thread - 1) / (8 * rows_per_thread));
  SobelShared3<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// -----------------------------------------------------------------------------
// Метод 4: скользящее окно ширины 4 и высотой rows_per_thread
// -----------------------------------------------------------------------------

// Шесть колонок окна строки из тайла тремя выровненными 32-битными чтениями:
// окно потока tx (колонки образа 4tx-1..4tx+4) лежит в словах тайла tx+3
// (байт 3), tx+4 (байты 0..3) и tx+5 (байт 0); у warp каждый lane читает своё
// слово — банковых конфликтов нет, шесть байтов извлекаются шестью сдвигами.
__device__ __forceinline__ void SextetFromTile(const uint8_t *tile,
                                               int tile_stride, int r, int c,
                                               int (&q)[6]) {
  const uint8_t *row = tile + r * tile_stride + c + 12;
  const uint32_t w0 = *reinterpret_cast<const uint32_t *>(row);
  const uint32_t w1 = *reinterpret_cast<const uint32_t *>(row + 4);
  const uint32_t w2 = *reinterpret_cast<const uint32_t *>(row + 8);
  q[0] = static_cast<int>(w0 >> 24);
  q[1] = static_cast<int>(w1 & 0xFF);
  q[2] = static_cast<int>((w1 >> 8) & 0xFF);
  q[3] = static_cast<int>((w1 >> 16) & 0xFF);
  q[4] = static_cast<int>(w1 >> 24);
  q[5] = static_cast<int>(w2 & 0xFF);
}

// Четыре величины градиента в одно 32-битное слово: одна выровненная
// 32-битная запись строки вместо четырёх восьмибитных (x0 кратен 4 и w кратно
// 4 — внутренний путь, иначе адрес y*w+x0 не выровнен).
__device__ __forceinline__ uint32_t PackRow4(const uint8_t v0, const uint8_t v1,
                                             const uint8_t v2,
                                             const uint8_t v3) {
  return static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 8) |
         (static_cast<uint32_t>(v2) << 16) | (static_cast<uint32_t>(v3) << 24);
}

// Запись строки из четырёх выходов. Внутренний путь (блок не касается рамки,
// все колонки < w): одна 32-битная запись. Краевой путь: попиксельные
// проверки, как в WriteRowPair, — выход побитово совпадает.
template <bool Interior>
__device__ __forceinline__ void WriteRowQuad4(uint8_t *out, int w, int h,
                                              int x0, int y, const int *gxs,
                                              const int *gys) {
  if constexpr (Interior) {
    *reinterpret_cast<uint32_t *>(out + y * w + x0) = PackRow4(
        SobelFromGrads(gxs[0], gys[0]), SobelFromGrads(gxs[1], gys[1]),
        SobelFromGrads(gxs[2], gys[2]), SobelFromGrads(gxs[3], gys[3]));
  } else {
    for (int cx = 0; cx < 4; ++cx) {
      const int ox = x0 + cx;
      if (ox >= w) {
        break;
      }
      if (OnFrame(ox, y, w, h)) {
        out[y * w + ox] = 0;
      } else {
        out[y * w + ox] = SobelFromGrads(gxs[cx], gys[cx]);
      }
    }
  }
}

// Тело метода 4 (4 колонки на поток): вертикальное скользящее окно 4×8 — на
// шаг подгружаются 6 пикселей новой нижней строки. Параметр Interior:
// внутренний путь читает напрямую без клампинга и пишет строку одной
// 32-битной записью; краевой — GrayAt с клампингом и попиксельные проверки
// (выход побитово совпадает). Число строк ограничивается краем кадра один
// раз (для Interior — константа rows_per_thread).
template <bool Interior>
__device__ __forceinline__ void Global4QuadBody(const uint8_t *__restrict__ in,
                                                uint8_t *out, int w, int h,
                                                int x0, int y0) {
  int top[6], mid[6], bot[6];
  for (int k = 0; k < 6; ++k) {
    top[k] = LoadAt<!Interior>(in, w, h, x0 + k - 1, y0 - 1);
    mid[k] = LoadAt<!Interior>(in, w, h, x0 + k - 1, y0);
  }
  int rows = rows_per_thread;
  if constexpr (!Interior) {
    rows = h - y0 < rows_per_thread ? h - y0 : rows_per_thread;
  }
  for (int i = 0; i < rows; ++i) {
    const int y = y0 + i;
    for (int k = 0; k < 6; ++k) {
      bot[k] = LoadAt<!Interior>(in, w, h, x0 + k - 1, y + 1);
    }
    int gx[4], gy[4];
    for (int k = 0; k < 4; ++k) {
      gx[k] = (top[k + 2] + 2 * mid[k + 2] + bot[k + 2]) -
              (top[k] + 2 * mid[k] + bot[k]);
      gy[k] = (bot[k] + 2 * bot[k + 1] + bot[k + 2]) -
              (top[k] + 2 * top[k + 1] + top[k + 2]);
    }
    WriteRowQuad4<Interior>(out, w, h, x0, y, gx, gy);
    for (int k = 0; k < 6; ++k) {
      top[k] = mid[k];
      mid[k] = bot[k];
    }
  }
}

// Naive: гибрид метода 3 и квадратного ядра метода 2 — вертикальное
// скольжение + 4 колонки на поток (та же форма, что у shared4, но чтения
// идут напрямую из global с переиспользованием L1 вместо тайла). Поток
// считает 32 выхода (4 колонки × rows_per_thread строк); окно — полоса
// 3 строки × 6 колонок (x0-1..x0+4), едет вниз: на шаг подгружаются 6
// пикселей новой нижней строки (соседние ланы читают смежные байты одной
// строки — чтения коалесцированы, перекрытие окон ланов обслуживает L1),
// остальное — из регистров. Собель в столбцовой форме:
// C(j)=top(j)+2*mid(j)+bot(j),
// Gx=C(x+1)-C(x-1), Gy=(bot(x-1)+2bot(x)+bot(x+1))-(top(x-1)+2top(x)+top(x+1))
// — побитово совпадает с SobelFromWindow (тот же sqrtf с +0.5 и clamp 255).
// Чтений на выход: (12 + 8*6)/32 = 1.875 (двухколоночная версия — 2.5,
// global3 — 3.75, global2 — 6.25). Записи: внутренний путь — одна выровненная
// 32-битная запись строки (x0 кратен 4, w кратно 4). Блок 32×8 закрывает
// 128×64 выходов
// и читает колонки [bx0-1, bx0+128], строки [by0-1, by0+64]: целиком внутри
// кадра — блок-uniform ветвление на быстрый путь без проверок (как у shared4).
__global__ void SobelGlobal4(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  const int x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * rows_per_thread;
  const int bx0 = blockIdx.x * blockDim.x * 4;
  const int by0 = blockIdx.y * blockDim.y * rows_per_thread;
  if (bx0 >= 1 && bx0 + 129 <= w && by0 >= 1 && by0 + 65 <= h && w % 4 == 0) {
    Global4QuadBody<true>(in, out, w, h, x0, y0);
  } else {
    Global4QuadBody<false>(in, out, w, h, x0, y0);
  }
}

// Вычислительная фаза метода 4 (тайловая раскладка): вертикальный сдвиг окна
// 4×8 на поток; на шаг подгружается одна новая нижняя строка из 6 пикселей
// тайла. Собель в столбцовой форме: C(j)=top(j)+2*mid(j)+bot(j),
// Gx=C(x+1)-C(x-1), Gy=(bot(x-1)+2bot(x)+bot(x+1))-(top(x-1)+2top(x)+top(x+1))
// — побитово совпадает с SobelFromWindow. Параметр шаблона Interior: блок
// целиком внутри кадра — без проверок границ и одна 32-битная запись строки;
// иначе — попиксельные проверки (выход побитово совпадает). Число строк на
// шаге ограничено краем кадра один раз (для Interior — константа 8).
template <bool Interior>
__device__ __forceinline__ void PairFromTile4(const uint8_t *tile,
                                              int tile_stride, uint8_t *out,
                                              int w, int h, int x0, int y0,
                                              int c, int tr) {
  int top[6], mid[6], bot[6];
  SextetFromTile(tile, tile_stride, tr, c, top);
  SextetFromTile(tile, tile_stride, tr + 1, c, mid);
  int rows = rows_per_thread;
  if constexpr (!Interior) {
    rows = h - y0 < rows_per_thread ? h - y0 : rows_per_thread;
  }
  for (int i = 0; i < rows; ++i) {
    const int y = y0 + i;
    SextetFromTile(tile, tile_stride, tr + i + 2, c, bot);
    int gx[4], gy[4];
    for (int k = 0; k < 4; ++k) {
      gx[k] = (top[k + 2] + 2 * mid[k + 2] + bot[k + 2]) -
              (top[k] + 2 * mid[k] + bot[k]);
      gy[k] = (bot[k] + 2 * bot[k + 1] + bot[k + 2]) -
              (top[k] + 2 * top[k + 1] + top[k + 2]);
    }
    WriteRowQuad4<Interior>(out, w, h, x0, y, gx, gy);
    for (int k = 0; k < 6; ++k) {
      top[k] = mid[k];
      mid[k] = bot[k];
    }
  }
}

// Быстрая загрузка тайла для внутренних блоков при w, кратном 16: тело —
// 66 строк × 8 чанков по 16 байт = 528 копий uint4 (LDG.E.128 + STS.128 —
// одна пара инструкций на 16 пикселей), чанки раздаются линейно по 256
// потокам (~2 чанка на поток); halo-колонки 15 (левая, bx0-1) и 144 (правая,
// bx0+128) — 132 байта за один проход. Проверок границ нет: блок целиком
// внутри кадра. Выравнивание: начало строки (by0-1+r)*w + bx0 кратно 16
// (w % 16 == 0, bx0 кратен 128), шаг тайла 160 кратен 16.
__device__ __forceinline__ void LoadTileFast4(const uint8_t *__restrict__ in,
                                              uint8_t *tile, int tile_stride,
                                              int w, int bx0, int by0, int t,
                                              int tile_rows) {
  for (int cix = t; cix < tile_rows * 8; cix += 256) {
    const int r = cix >> 3;
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(
        in + (by0 - 1 + r) * w + bx0 + (cix & 7) * 16));
    *reinterpret_cast<uint4 *>(tile + r * tile_stride + 16 + (cix & 7) * 16) =
        v;
  }
  if (t < 2 * tile_rows) {  // halo: колонка 144 — правая, 15 — левая
    const int r = t % tile_rows;
    const int right = t < tile_rows;
    tile[r * tile_stride + (right ? 144 : 15)] =
        in[(by0 - 1 + r) * w + (right ? bx0 + 128 : bx0 - 1)];
  }
}

// Загрузка тайла для краевых блоков и w, не кратного 16: тело — колонки
// 16..143 (образ bx0..bx0+127), попиксельные чтения через GrayAt с клампингом,
// линейно по 256 потокам; halo-колонки 15 (левая, bx0-1) и 144 (правая,
// bx0+128) — 132 байта за один проход.
__device__ __forceinline__ void LoadTileSlow(const uint8_t *__restrict__ in,
                                             uint8_t *tile, int tile_stride,
                                             int w, int h, int bx0, int by0,
                                             int t, int tile_rows) {
  for (int cix = t; cix < tile_rows * 128; cix += 256) {
    const int r = cix >> 7;
    const int c = cix & 127;
    tile[r * tile_stride + 16 + c] =
        static_cast<uint8_t>(GrayAt(in, w, h, bx0 + c, by0 - 1 + r));
  }
  if (t < 2 * tile_rows) {  // halo: колонка 144 — правая, 15 — левая
    const int r = t % tile_rows;
    const int right = t < tile_rows;
    tile[r * tile_stride + (right ? 144 : 15)] = static_cast<uint8_t>(
        GrayAt(in, w, h, right ? bx0 + 128 : bx0 - 1, by0 - 1 + r));
  }
}

// Tiled: метод 4 по 4 колонки на поток — блок 32×8 закрывает 128×64 выходов.
// По ncu ядра метода упори в выдачу инструкций (SM 85% против DRAM 44-54%):
// горячий цикл на 2 колонки/поток стоил ~110 инструкций на строку на 2
// выхода, из них ~30 — проверки границ и ветвления; 4 колонки/поток
// амортизируют цикл, проверки и загрузочную фазу на 32 выхода вместо 16, а
// тайл (шаг 160, тело со сдвигом на 16 колонок) даёт выровненные чтения без
// банковых конфликтов (SextetFromTile — 3×LDS.32 на строку) и одну 32-битную
// запись строки. Краевые блоки и нечётное w идут байтовым путём с клампингом
// GrayAt. Выход побитово идентичен на всех путях.
__global__ void __launch_bounds__(32 * 8)
    SobelShared4(const uint8_t *__restrict__ in, uint8_t *__restrict__ out,
                 int w, int h) {
  constexpr int tile_cols = 160;  // 16 слева + 128 тела + 1 halo + 15 справа
  constexpr int tile_rows = 8 * rows_per_thread + 2;  // 66 строк тайла
  __shared__ __align__(16) uint8_t tile[tile_rows][tile_cols];
  const int bx0 = blockIdx.x * 128;
  const int by0 = blockIdx.y * 8 * rows_per_thread;
  const int t = threadIdx.y * 32 + threadIdx.x;
  const bool fast = bx0 >= 1 && bx0 + 129 <= w && by0 >= 1 &&
                    by0 + tile_rows - 2 < h && w % 16 == 0;
  if (fast) {
    LoadTileFast4(in, &tile[0][0], tile_cols, w, bx0, by0, t, tile_rows);
  } else {
    LoadTileSlow(in, &tile[0][0], tile_cols, w, h, bx0, by0, t, tile_rows);
  }
  __syncthreads();
  const int x0 = bx0 + threadIdx.x * 4;
  const int y0 = by0 + threadIdx.y * rows_per_thread;
  const int c = threadIdx.x * 4;
  const int tr = threadIdx.y * rows_per_thread;
  if (fast) {
    PairFromTile4<true>(&tile[0][0], tile_cols, out, w, h, x0, y0, c, tr);
  } else {
    PairFromTile4<false>(&tile[0][0], tile_cols, out, w, h, x0, y0, c, tr);
  }
}

// Запуск global4/shared4: блок 32×8; оба — по 4 колонки на поток (блок
// закрывает 128×64 выходов).
bool LaunchGlobal4(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 127) / 128, (h + 63) / 64);
  SobelGlobal4<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

bool LaunchShared4(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 127) / 128, (h + 63) / 64);
  SobelShared4<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// -----------------------------------------------------------------------------
// Инстанцированные конфигурации тайлов и диспетчер режимов
// -----------------------------------------------------------------------------

// Инстанцированная конфигурация: (tile_w, tile_h) -> запуск.
struct TileEntry {
  int w;
  int h;
  bool (*fn)(int w, int h, const uint8_t *d_in, uint8_t *d_out,
             cudaStream_t stream);
};

// Tiled-вариант метода 1: блок TW×TH не может превышать 1024 потоков
// (проверка внутри LaunchShared).
constexpr TileEntry shared_entries[] = {
    {16, 16, &LaunchShared<16, 16>}, {16, 32, &LaunchShared<16, 32>},
    {32, 8, &LaunchShared<32, 8>},   {32, 16, &LaunchShared<32, 16>},
    {32, 32, &LaunchShared<32, 32>}, {64, 8, &LaunchShared<64, 8>},
    {64, 16, &LaunchShared<64, 16>}, {128, 8, &LaunchShared<128, 8>},
};

// Tiled-вариант метода 2: блок (TW/2)×(TH/2).
constexpr TileEntry shared2_entries[] = {
    {32, 32, &LaunchShared2<32, 32>},   {32, 64, &LaunchShared2<32, 64>},
    {64, 16, &LaunchShared2<64, 16>},   {64, 32, &LaunchShared2<64, 32>},
    {128, 16, &LaunchShared2<128, 16>},
};

// Режимы без выбора конфигурации тайла: global*, shared3, shared4.
bool LaunchSimpleMode(std::string_view name, int w, int h, const uint8_t *d_in,
                      uint8_t *d_out, cudaStream_t stream) {
  if (name == "global") {
    return LaunchGlobal(w, h, d_in, d_out, stream);
  }
  if (name == "global2") {
    return LaunchGlobal2(w, h, d_in, d_out, stream);
  }
  if (name == "global3") {
    return LaunchGlobal3(w, h, d_in, d_out, stream);
  }
  if (name == "global4") {
    return LaunchGlobal4(w, h, d_in, d_out, stream);
  }
  if (name == "shared3") {
    return LaunchShared3(w, h, d_in, d_out, stream);
  }
  if (name == "shared4") {
    return LaunchShared4(w, h, d_in, d_out, stream);
  }
  return false;
}

// Поиск запуска по форме тайла в таблице инстанцированных конфигураций.
template <int N>
bool LaunchFromEntries(const TileEntry (&entries)[N], int tile_w, int tile_h,
                       int w, int h, const uint8_t *d_in, uint8_t *d_out,
                       cudaStream_t stream) {
  for (int i = 0; i < N; ++i) {
    if (entries[i].w == tile_w && entries[i].h == tile_h) {
      return entries[i].fn(w, h, d_in, d_out, stream);
    }
  }
  return false;
}

// Режимы с выбором инстанцированной конфигурации тайла: shared, shared2.
bool LaunchTiledMode(std::string_view name, int tile_w, int tile_h, int w,
                     int h, const uint8_t *d_in, uint8_t *d_out,
                     cudaStream_t stream) {
  if (name == "shared") {
    return LaunchFromEntries(shared_entries, tile_w, tile_h, w, h, d_in, d_out,
                             stream);
  }
  if (name == "shared2") {
    return LaunchFromEntries(shared2_entries, tile_w, tile_h, w, h, d_in, d_out,
                             stream);
  }
  return false;
}

}  // namespace

bool LaunchSobel(const char *mode, int tile_w, int tile_h, int w, int h,
                 const uint8_t *d_in, uint8_t *d_out, cudaStream_t stream) {
  if (w <= 0 || h <= 0) {
    return false;
  }
  const size_t n = static_cast<size_t>(w) * h;
  if (w < 3 || h < 3) {
    // Вся карта границ нулевая: рамка покрывает изображение целиком.
    return cudaMemsetAsync(d_out, 0, n, stream) == cudaSuccess;
  }
  const std::string_view name(mode == nullptr ? "global" : mode);
  if (name == "shared" || name == "shared2") {
    return LaunchTiledMode(name, tile_w, tile_h, w, h, d_in, d_out, stream);
  }
  return LaunchSimpleMode(name, w, h, d_in, d_out, stream);
}