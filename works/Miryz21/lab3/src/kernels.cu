// Lab 3: оператор Собеля на CUDA.
//
// Вход — grayscale-изображение w×h (uint8, row-major), выход — карта границ
// того же размера: на рамке 0, внутри round(sqrt(Gx^2 + Gy^2)) с ограничением
// 255. Три режима:
//   global  — каждый поток читает своё окно 3×3 прямо из global memory;
//   shared  — блок загружает в shared memory тайл TW×TH и halo ширины 1
//             (полосу соседей, включая углы), потоки считают из тайла;
//   shared2 — тот же тайл, halo ширины 2, один поток считает блок 2×2 (4
//             выхода): halo-трафик на выход тот же, а чтений shared на выход
//             вчетверо меньше за счёт переиспользования общих пикселей.
// Halo грузится с clamp к краям изображения; рамочные выходы обнуляются.

#include <cuda_runtime.h>

#include <cstdint>
#include <string_view>

#include "kernels.h"

namespace {

__device__ __forceinline__ int GrayAt(const uint8_t *__restrict__ img, int w, int h, int x, int y) {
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
// Gx = (r2c2 + 2*r1c2 + r0c2) - (r2c0 + 2*r1c0 + r0c0),
// Gy = (r2c0 + 2*r2c1 + r2c2) - (r0c0 + 2*r0c1 + r0c2),
// результат = min(255, floor(sqrt(Gx^2 + Gy^2) + 0.5)).
__device__ __forceinline__ uint8_t SobelFromWindow(int r0c0, int r0c1, int r0c2, int r1c0, int r1c2,
                                                   int r2c0, int r2c1, int r2c2) {
    const int gx = (r0c2 + 2 * r1c2 + r2c2) - (r0c0 + 2 * r1c0 + r2c0);
    const int gy = (r2c0 + 2 * r2c1 + r2c2) - (r0c0 + 2 * r0c1 + r0c2);
    const float mag = sqrtf(static_cast<float>(gx * gx + gy * gy) + 0.5f);
    int out = static_cast<int>(mag);
    if (out > 255) {
        out = 255;
    }
    return static_cast<uint8_t>(out);
}

__global__ void SobelGlobal(const uint8_t *__restrict__ in, uint8_t *__restrict__ out, int w,
                            int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) {
        return;
    }
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
        out[y * w + x] = 0;
        return;
    }
    out[y * w + x] = SobelFromWindow(GrayAt(in, w, h, x - 1, y - 1), GrayAt(in, w, h, x, y - 1),
                                     GrayAt(in, w, h, x + 1, y - 1), GrayAt(in, w, h, x - 1, y),
                                     GrayAt(in, w, h, x + 1, y), GrayAt(in, w, h, x - 1, y + 1),
                                     GrayAt(in, w, h, x, y + 1), GrayAt(in, w, h, x + 1, y + 1));
}

// TW×TH выходов на блок, shared-тайл (TW+2)×(TH+2) с halo ширины 1.
template <int TW, int TH>
__global__ void SobelShared(const uint8_t *__restrict__ in, uint8_t *__restrict__ out, int w,
                            int h) {
    __shared__ uint8_t tile[TH + 2][TW + 2];
    const int bx0 = blockIdx.x * TW;
    const int by0 = blockIdx.y * TH;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nt = TW * TH;
    for (int idx = tid; idx < (TH + 2) * (TW + 2); idx += nt) {
        const int rx = idx % (TW + 2);
        const int ry = idx / (TW + 2);
        tile[ry][rx] = static_cast<uint8_t>(GrayAt(in, w, h, bx0 + rx - 1, by0 + ry - 1));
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
    out[oy * w + ox] = SobelFromWindow(tile[sy - 1][sx - 1], tile[sy - 1][sx], tile[sy - 1][sx + 1],
                                       tile[sy][sx - 1], tile[sy][sx + 1], tile[sy + 1][sx - 1],
                                       tile[sy + 1][sx], tile[sy + 1][sx + 1]);
}

// TW×TH выходов на блок (TW/2)×(TH/2) потоков, shared-тайл (TW+4)×(TH+4)
// с halo ширины 2: поток считает выходы (2tx+cx, 2ty+cy), cx,cy в {0,1}, и
// переиспользует прочитанные из shared пиксели соседними выходами.
template <int TW, int TH>
__global__ void SobelShared2(const uint8_t *__restrict__ in, uint8_t *__restrict__ out, int w,
                             int h) {
    __shared__ uint8_t tile[TH + 4][TW + 4];
    const int bx0 = blockIdx.x * TW;
    const int by0 = blockIdx.y * TH;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nt = (TW / 2) * (TH / 2);
    for (int idx = tid; idx < (TH + 4) * (TW + 4); idx += nt) {
        const int rx = idx % (TW + 4);
        const int ry = idx / (TW + 4);
        tile[ry][rx] = static_cast<uint8_t>(GrayAt(in, w, h, bx0 + rx - 2, by0 + ry - 2));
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
            out[oy * w + ox] =
                SobelFromWindow(tile[sy + cy - 1][sx + cx - 1], tile[sy + cy - 1][sx + cx],
                                tile[sy + cy - 1][sx + cx + 1], tile[sy + cy][sx + cx - 1],
                                tile[sy + cy][sx + cx + 1], tile[sy + cy + 1][sx + cx - 1],
                                tile[sy + cy + 1][sx + cx], tile[sy + cy + 1][sx + cx + 1]);
        }
    }
}

// Запуск ядра global: блок 32×8, сетка по ceil.
bool LaunchGlobal(int w, int h, const uint8_t *d_in, uint8_t *d_out, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((w + 31) / 32, (h + 7) / 8);
    SobelGlobal<<<grid, block, 0, stream>>>(d_in, d_out, w, h);
    return cudaGetLastError() == cudaSuccess;
}

// Запуск shared/shared2 для конфигурации тайла TW×TH. Для shared2 блок
// (TW/2)×(TH/2); для shared блок TW×TH не может превышать 1024 потоков.
template <int TW, int TH>
bool LaunchSharedMode(bool shared2, int w, int h, const uint8_t *d_in, uint8_t *d_out,
                      cudaStream_t stream) {
    const dim3 grid((w + TW - 1) / TW, (h + TH - 1) / TH);
    if (shared2) {
        const dim3 block(TW / 2, TH / 2);
        SobelShared2<TW, TH><<<grid, block, 0, stream>>>(d_in, d_out, w, h);
        return cudaGetLastError() == cudaSuccess;
    }
    if constexpr (TW * TH > 1024) {
        return false;
    }
    const dim3 block(TW, TH);
    SobelShared<TW, TH><<<grid, block, 0, stream>>>(d_in, d_out, w, h);
    return cudaGetLastError() == cudaSuccess;
}

// Инстанцированные конфигурации тайлов: (tile_w, tile_h) -> запуск.
struct SharedEntry {
    int w;
    int h;
    bool (*fn)(bool shared2, int w, int h, const uint8_t *d_in, uint8_t *d_out,
               cudaStream_t stream);
};

constexpr SharedEntry kSharedEntries[] = {
    {16, 16, &LaunchSharedMode<16, 16>},   {16, 32, &LaunchSharedMode<16, 32>},
    {32, 8, &LaunchSharedMode<32, 8>},     {32, 16, &LaunchSharedMode<32, 16>},
    {32, 32, &LaunchSharedMode<32, 32>},   {32, 64, &LaunchSharedMode<32, 64>},
    {64, 8, &LaunchSharedMode<64, 8>},     {64, 16, &LaunchSharedMode<64, 16>},
    {64, 32, &LaunchSharedMode<64, 32>},   {128, 8, &LaunchSharedMode<128, 8>},
    {128, 16, &LaunchSharedMode<128, 16>},
};

} // namespace

bool LaunchSobel(const char *mode, int tile_w, int tile_h, int w, int h, const uint8_t *d_in,
                 uint8_t *d_out, cudaStream_t stream) {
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
    const bool shared2 = name == "shared2";
    if (!shared2 && name != "shared") {
        return false;
    }
    for (const SharedEntry &entry : kSharedEntries) {
        if (entry.w == tile_w && entry.h == tile_h) {
            return entry.fn(shared2, w, h, d_in, d_out, stream);
        }
    }
    return false;
}
