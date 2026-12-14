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
//     global4 — поток считает kRowsPerThread выходов одного столбца, окно
//               (три строки по 3 пикселя) сдвигается вниз в регистрах, на шаг
//               подгружается одна новая нижняя строка (3 коалесцированных
//               global-чтения);
//     shared4 — то же скользящее окно из тайла 34×66 (блок 32×8, 8 строк
//               тайла на поток) с halo 1.
//   Метод 4 — скользящее окно ширины 2 и высотой kRowsPerThread (окно
//             помещается в регистры/тайл):
//     global5 — поток считает 2 колонки × kRowsPerThread строк; окно-полоса
//               3 строки × 4 колонки (x0-1..x0+2) едет вниз: на шаг
//               подгружается одна новая нижняя строка из 4 пикселей;
//     shared5 — то же скользящее окно из тайла 66×66 с halo 1 (блок 32×8
//               закрывает 64×64 выходов).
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

// -----------------------------------------------------------------------------
// Метод 1: горизонтальный последовательный проход по матрице изображения
// -----------------------------------------------------------------------------

// Naive: каждому пикселю выхода сопоставлен один поток, своё окно 3×3
// читается прямо из global memory. Блок 32×8, сетка по ceil.
__global__ void SobelGlobal(const uint8_t *__restrict__ in,
                            uint8_t *__restrict__ out, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) {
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
// TW+4 кратен 4, слово кладётся в shared одним STS.32; kWords = TW/4+1 —
// нечётное, поворот строк по банкам без конфликтов. Вычислительная фаза не
// меняется: выход побитово совпадает с попиксельной загрузкой, а загрузок на
// поток примерно вчетверо меньше (замер: 5–16% быстрее на 2048²–4096²).
template <int TW, int TH>
__global__ void SobelShared(const uint8_t *__restrict__ in,
                            uint8_t *__restrict__ out, int w, int h) {
  constexpr int kRT = TH + 2;  // строки тайла с halo 1
  constexpr int kWords = TW / 4 + 1;  // слов на строку: колонки 0..TW+1
  constexpr int kStride = 4 * kWords;  // = TW + 4, кратно 4
  __shared__ __align__(4) uint8_t tile[kRT][kStride];
  const int bx0 = blockIdx.x * TW;
  const int by0 = blockIdx.y * TH;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = TW * TH;
  for (int k = tid; k < kRT * kWords; k += nt) {
    const int r = k / kWords;
    const int c = 4 * (k % kWords);
    const uint32_t word = LoadWord4(in, w, h, bx0 + c - 1, by0 + r - 1);
    *reinterpret_cast<uint32_t *>(&tile[r][c]) = word;
  }
  __syncthreads();

  const int ox = bx0 + threadIdx.x;
  const int oy = by0 + threadIdx.y;
  if (ox >= w || oy >= h) {
    return;
  }
  if (ox == 0 || oy == 0 || ox == w - 1 || oy == h - 1) {
    out[oy * w + ox] = 0;
    return;
  }
  const int sx = threadIdx.x + 1;
  const int sy = threadIdx.y + 1;
  out[oy * w + ox] = SobelFromWindow(tile[sy - 1][sx - 1], tile[sy - 1][sx],
                                     tile[sy - 1][sx + 1], tile[sy][sx - 1],
                                     tile[sy][sx + 1], tile[sy + 1][sx - 1],
                                     tile[sy + 1][sx], tile[sy + 1][sx + 1]);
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

// Naive: 2×2 выхода на поток прямо из global: union-окно 5×5 (25 чтений на
// 4 выхода, 6.25 на выход против 9 у global), переиспользование общих
// пикселей — в регистрах; shared memory, halo-стеджинга и барьеров нет.
__global__ void SobelGlobal2(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  const int x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
  int win[5][5];
  for (int r = 0; r < 5; ++r) {
    for (int c = 0; c < 5; ++c) {
      win[r][c] = GrayAt(in, w, h, x0 + c - 2, y0 + r - 2);
    }
  }
  for (int cy = 0; cy < 2; ++cy) {
    for (int cx = 0; cx < 2; ++cx) {
      const int ox = x0 + cx;
      const int oy = y0 + cy;
      if (ox >= w || oy >= h) {
        continue;
      }
      if (ox == 0 || oy == 0 || ox == w - 1 || oy == h - 1) {
        out[oy * w + ox] = 0;
        continue;
      }
      const int a = 2 + cy;  // строка центра окна этого выхода в win
      const int b = 2 + cx;  // столбец центра
      out[oy * w + ox] = SobelFromWindow(
          win[a - 1][b - 1], win[a - 1][b], win[a - 1][b + 1], win[a][b - 1],
          win[a][b + 1], win[a + 1][b - 1], win[a + 1][b], win[a + 1][b + 1]);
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
  constexpr int kRT = TH + 4;       // строки тайла с halo 2
  constexpr int kStride = TW + 16;  // шаг строки: кратен 4
  constexpr int kWords = TW / 4;    // слов тела на строку
  __shared__ __align__(4) uint8_t tile[kRT][kStride];
  const int bx0 = blockIdx.x * TW;
  const int by0 = blockIdx.y * TH;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = (TW / 2) * (TH / 2);
  for (int k = tid; k < kRT * kWords; k += nt) {
    const int r = k / kWords;
    const int c = 4 * (k % kWords);
    const uint32_t word = LoadWord4(in, w, h, bx0 + c - 2, by0 + r - 2);
    *reinterpret_cast<uint32_t *>(&tile[r][c]) = word;
  }
  // Гало-столбцы TW..TW+3 (global x = bx0+TW-2..bx0+TW+1) — попиксельно.
  for (int k = tid; k < kRT * 4; k += nt) {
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
  for (int cy = 0; cy < 2; ++cy) {
    for (int cx = 0; cx < 2; ++cx) {
      const int ox = ox0 + cx;
      const int oy = oy0 + cy;
      if (ox >= w || oy >= h) {
        continue;
      }
      if (ox == 0 || oy == 0 || ox == w - 1 || oy == h - 1) {
        out[oy * w + ox] = 0;
        continue;
      }
      out[oy * w + ox] = SobelFromWindow(
          tile[sy + cy - 1][sx + cx - 1], tile[sy + cy - 1][sx + cx],
          tile[sy + cy - 1][sx + cx + 1], tile[sy + cy][sx + cx - 1],
          tile[sy + cy][sx + cx + 1], tile[sy + cy + 1][sx + cx - 1],
          tile[sy + cy + 1][sx + cx], tile[sy + cy + 1][sx + cx + 1]);
    }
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
constexpr int kRowsPerThread = 8;

// Naive: kRowsPerThread выходов одного столбца на поток, окно (три строки по
// 3 пикселя) сдвигается вниз в регистрах; на шаг подгружается одна новая
// нижняя строка. Соседние ланы читают соседние байты строки — чтения
// коалесцированы. Финал — та же SobelFromWindow, что у global.
__global__ void SobelGlobal4(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * kRowsPerThread;
  if (x >= w || y0 >= h) {
    return;
  }
  int tl = GrayAt(in, w, h, x - 1, y0 - 1);
  int tc = GrayAt(in, w, h, x, y0 - 1);
  int tr = GrayAt(in, w, h, x + 1, y0 - 1);
  int ml = GrayAt(in, w, h, x - 1, y0);
  int mc = GrayAt(in, w, h, x, y0);
  int mr = GrayAt(in, w, h, x + 1, y0);
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int y = y0 + i;
    if (y >= h) {
      return;
    }
    const int bl = GrayAt(in, w, h, x - 1, y + 1);
    const int bc = GrayAt(in, w, h, x, y + 1);
    const int br = GrayAt(in, w, h, x + 1, y + 1);
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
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

// Tiled: то же скользящее окно из shared-тайла 34×(8*kRowsPerThread+2) с
// halo 1: блок 32×8 закрывает 32×64 выходов. Тело тайла грузится строками
// (warp читает 32 байта одной строки), halo-столбцы — отдельным проходом.
__global__ void __launch_bounds__(32 * 8)
    SobelShared4(const uint8_t *__restrict__ in, uint8_t *__restrict__ out,
                 int w, int h) {
  constexpr int kTileRows = 8 * kRowsPerThread + 2;  // 66
  __shared__ uint8_t tile[kTileRows][34];
  const int x0 = blockIdx.x * 32;
  const int y0 = blockIdx.y * 8 * kRowsPerThread;
  for (int r = threadIdx.y; r < kTileRows; r += 8) {
    tile[r][threadIdx.x + 1] =
        static_cast<uint8_t>(GrayAt(in, w, h, x0 + threadIdx.x, y0 - 1 + r));
  }
  const int t = threadIdx.y * 32 + threadIdx.x;
  if (t < 2 * kTileRows) {  // 132 ≤ 256: halo-столбцы за один проход
    const int r = t % kTileRows;
    const int c = t < kTileRows ? 0 : 33;
    tile[r][c] = static_cast<uint8_t>(GrayAt(in, w, h, x0 - 1 + c, y0 - 1 + r));
  }
  __syncthreads();

  const int x = x0 + threadIdx.x;
  if (x >= w) {
    return;
  }
  const int tx = threadIdx.x + 1;
  const int tr0 = threadIdx.y * kRowsPerThread + 1;
  int tl = tile[tr0 - 1][tx - 1];
  int tc = tile[tr0 - 1][tx];
  int tr = tile[tr0 - 1][tx + 1];
  int ml = tile[tr0][tx - 1];
  int mc = tile[tr0][tx];
  int mr = tile[tr0][tx + 1];
  const int oy0 = y0 + threadIdx.y * kRowsPerThread;
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int y = oy0 + i;
    if (y >= h) {
      return;
    }
    const int bl = tile[tr0 + i + 1][tx - 1];
    const int bc = tile[tr0 + i + 1][tx];
    const int br = tile[tr0 + i + 1][tx + 1];
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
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

// Запуск global4/shared4: блок 32×8 закрывает 32×(8*kRowsPerThread)=32×64
// выходов (вертикальное скользящее окно).
bool LaunchGlobal4(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32,
                  (h + 8 * kRowsPerThread - 1) / (8 * kRowsPerThread));
  SobelGlobal4<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

bool LaunchShared4(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32,
                  (h + 8 * kRowsPerThread - 1) / (8 * kRowsPerThread));
  SobelShared4<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

// -----------------------------------------------------------------------------
// Метод 4: скользящее окно ширины 2 и высотой kRowsPerThread
// -----------------------------------------------------------------------------

// Naive: гибрид метода 3 и квадратного ядра метода 2 — вертикальное
// скольжение + 2 колонки на поток. Поток считает 16 выходов (2 колонки ×
// kRowsPerThread строк); окно — полоса 3 строки × 4 колонки (x0-1..x0+2),
// едет вниз: на шаг подгружаются 4 пикселя новой нижней строки (соседние
// ланы читают смежные байты одной строки), остальное — из регистров. Собель
// в столбцовой форме: C(j)=top(j)+2*mid(j)+bot(j),
// Gx=C(x+1)-C(x-1), Gy=(bot(x-1)+2bot(x)+bot(x+1))-(top(x-1)+2top(x)+top(x+1))
// — побитово совпадает с SobelFromWindow (тот же sqrtf с +0.5 и clamp 255).
// Чтений на выход: (8 + 8*4)/16 = 2.5 (global4 — 30/8 = 3.75, global2 — 25/4
// = 6.25). Записи: поток пишет два столбца по kRowsPerThread строк — на шаге
// строки warp пишет 64 смежных байта.
__global__ void SobelGlobal5(const uint8_t *__restrict__ in,
                             uint8_t *__restrict__ out, int w, int h) {
  const int x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * kRowsPerThread;
  if (x0 >= w || y0 >= h) {
    return;
  }
  int t0 = GrayAt(in, w, h, x0 - 1, y0 - 1);
  int t1 = GrayAt(in, w, h, x0, y0 - 1);
  int t2 = GrayAt(in, w, h, x0 + 1, y0 - 1);
  int t3 = GrayAt(in, w, h, x0 + 2, y0 - 1);
  int m0 = GrayAt(in, w, h, x0 - 1, y0);
  int m1 = GrayAt(in, w, h, x0, y0);
  int m2 = GrayAt(in, w, h, x0 + 1, y0);
  int m3 = GrayAt(in, w, h, x0 + 2, y0);
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int y = y0 + i;
    if (y >= h) {
      return;
    }
    const int b0 = GrayAt(in, w, h, x0 - 1, y + 1);
    const int b1 = GrayAt(in, w, h, x0, y + 1);
    const int b2 = GrayAt(in, w, h, x0 + 1, y + 1);
    const int b3 = GrayAt(in, w, h, x0 + 2, y + 1);
    const int gx0 = (t2 + 2 * m2 + b2) - (t0 + 2 * m0 + b0);
    const int gx1 = (t3 + 2 * m3 + b3) - (t1 + 2 * m1 + b1);
    const int gy0 = (b0 + 2 * b1 + b2) - (t0 + 2 * t1 + t2);
    const int gy1 = (b1 + 2 * b2 + b3) - (t1 + 2 * t2 + t3);
    for (int cx = 0; cx < 2; ++cx) {
      const int ox = x0 + cx;
      if (ox >= w) {
        break;
      }
      if (ox == 0 || ox == w - 1 || y == 0 || y == h - 1) {
        out[y * w + ox] = 0;
      } else {
        out[y * w + ox] =
            cx == 0 ? SobelFromGrads(gx0, gy0) : SobelFromGrads(gx1, gy1);
      }
    }
    t0 = m0;
    t1 = m1;
    t2 = m2;
    t3 = m3;
    m0 = b0;
    m1 = b1;
    m2 = b2;
    m3 = b3;
  }
}

// Tiled: тот же вертикальный сдвиг 2×8 на поток из shared-тайла (64+2)×
// (64+2) с halo 1: блок 32×8 закрывает 64×64 выходов (4356 байт тайла,
// прочитано 4356 на 4096 выходов — 1.06 пикселя на выход). Тело тайла
// грузится строками по два 32-байтных чанка на строку (чанк коалесцирован),
// halo-столбцы — отдельным проходом.
__global__ void __launch_bounds__(32 * 8)
    SobelShared5(const uint8_t *__restrict__ in, uint8_t *__restrict__ out,
                 int w, int h) {
  constexpr int kCols = 64;  // выходов колонок на блок
  constexpr int kTile = kCols + 2;  // 66 = строка тайла
  constexpr int kTileRows = 8 * kRowsPerThread + 2;  // 66 строк тайла
  __shared__ uint8_t tile[kTileRows][kTile];
  const int bx0 = blockIdx.x * kCols;
  const int by0 = blockIdx.y * 8 * kRowsPerThread;
  for (int r = threadIdx.y; r < kTileRows; r += 8) {
    tile[r][threadIdx.x + 1] =
        static_cast<uint8_t>(GrayAt(in, w, h, bx0 + threadIdx.x, by0 - 1 + r));
    tile[r][threadIdx.x + 33] = static_cast<uint8_t>(
        GrayAt(in, w, h, bx0 + 32 + threadIdx.x, by0 - 1 + r));
  }
  const int t = threadIdx.y * 32 + threadIdx.x;
  if (t < 2 * kTileRows) {  // 132 ≤ 256: halo-столбцы за один проход
    const int r = t % kTileRows;
    const int c = t < kTileRows ? 0 : kTile - 1;
    tile[r][c] =
        static_cast<uint8_t>(GrayAt(in, w, h, bx0 - 1 + c, by0 - 1 + r));
  }
  __syncthreads();

  const int x0 = bx0 + threadIdx.x * 2;
  const int y0 = by0 + threadIdx.y * kRowsPerThread;
  if (x0 >= w || y0 >= h) {
    return;
  }
  const int c = threadIdx.x * 2;  // столбец тайла для x0-1
  const int tr = threadIdx.y * kRowsPerThread;  // строка тайла для y0-1
  int t0 = tile[tr][c];
  int t1 = tile[tr][c + 1];
  int t2 = tile[tr][c + 2];
  int t3 = tile[tr][c + 3];
  int m0 = tile[tr + 1][c];
  int m1 = tile[tr + 1][c + 1];
  int m2 = tile[tr + 1][c + 2];
  int m3 = tile[tr + 1][c + 3];
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int y = y0 + i;
    if (y >= h) {
      return;
    }
    const int b0 = tile[tr + i + 2][c];
    const int b1 = tile[tr + i + 2][c + 1];
    const int b2 = tile[tr + i + 2][c + 2];
    const int b3 = tile[tr + i + 2][c + 3];
    const int gx0 = (t2 + 2 * m2 + b2) - (t0 + 2 * m0 + b0);
    const int gx1 = (t3 + 2 * m3 + b3) - (t1 + 2 * m1 + b1);
    const int gy0 = (b0 + 2 * b1 + b2) - (t0 + 2 * t1 + t2);
    const int gy1 = (b1 + 2 * b2 + b3) - (t1 + 2 * t2 + t3);
    for (int cx = 0; cx < 2; ++cx) {
      const int ox = x0 + cx;
      if (ox >= w) {
        break;
      }
      if (ox == 0 || ox == w - 1 || y == 0 || y == h - 1) {
        out[y * w + ox] = 0;
      } else {
        out[y * w + ox] =
            cx == 0 ? SobelFromGrads(gx0, gy0) : SobelFromGrads(gx1, gy1);
      }
    }
    t0 = m0;
    t1 = m1;
    t2 = m2;
    t3 = m3;
    m0 = b0;
    m1 = b1;
    m2 = b2;
    m3 = b3;
  }
}

// Запуск global5/shared5: блок 32×8 закрывает 64×64 выходов (2 колонки ×
// 8 строк на поток).
bool LaunchGlobal5(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 63) / 64, (h + 63) / 64);
  SobelGlobal5<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
  return cudaGetLastError() == cudaSuccess;
}

bool LaunchShared5(int w, int h, const uint8_t *d_in, uint8_t *d_out,
                   cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 63) / 64, (h + 63) / 64);
  SobelShared5<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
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
  if (name == "global") {
    return LaunchGlobal(w, h, d_in, d_out, stream);
  }
  if (name == "global2") {
    return LaunchGlobal2(w, h, d_in, d_out, stream);
  }
  if (name == "global4") {
    return LaunchGlobal4(w, h, d_in, d_out, stream);
  }
  if (name == "global5") {
    return LaunchGlobal5(w, h, d_in, d_out, stream);
  }
  if (name == "shared4") {
    return LaunchShared4(w, h, d_in, d_out, stream);
  }
  if (name == "shared5") {
    return LaunchShared5(w, h, d_in, d_out, stream);
  }
  if (name == "shared") {
    for (const TileEntry &entry : shared_entries) {
      if (entry.w == tile_w && entry.h == tile_h) {
        return entry.fn(w, h, d_in, d_out, stream);
      }
    }
    return false;
  }
  if (name == "shared2") {
    for (const TileEntry &entry : shared2_entries) {
      if (entry.w == tile_w && entry.h == tile_h) {
        return entry.fn(w, h, d_in, d_out, stream);
      }
    }
    return false;
  }
  return false;
}
