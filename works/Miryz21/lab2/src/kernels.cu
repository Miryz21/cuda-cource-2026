// Lab 2: GEMM на CUDA — наивное ядро, tiled-ядро с shared memory, демон bank conflicts.
//
// Все матрицы хранятся по строкам (row-major). Тiled-ядро загружает в shared memory
// тайл A размером tile×tile и тайл B размером tile×tile по колонкам тайла C, синхронизируется
// на каждой итерации по K и аккумулирует произведение в регистровый аккумулятор.

#include <cuda_runtime.h>

#include <cstdio>

#include "kernels.h"

namespace {

__global__ void MatmulNaive(const float *__restrict__ a, const float *__restrict__ b,
                            float *__restrict__ c, GemmDims dims) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    float acc = 0.0f;
    for (int p = 0; p < dims.k; ++p) {
        acc += a[row * dims.k + p] * b[p * dims.n + col];
    }
    c[row * dims.n + col] = acc;
}

template <int TILE>
__global__ void MatmulTiled(const float *__restrict__ a, const float *__restrict__ b,
                            float *__restrict__ c, GemmDims dims) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    const int col = blockIdx.x * TILE + threadIdx.x;
    const int row = blockIdx.y * TILE + threadIdx.y;
    float acc = 0.0f;

    // Количество полных тайлов по K; неполный хвост читается с проверкой границ.
    const int full_tiles = dims.k / TILE;

    for (int t = 0; t < full_tiles; ++t) {
        const int ka = t * TILE + threadIdx.x;
        tile_a[threadIdx.y][threadIdx.x] = (row < dims.m) ? a[row * dims.k + ka] : 0.0f;
        const int kb = (t * TILE + threadIdx.y) * dims.n + col;
        tile_b[threadIdx.y][threadIdx.x] = (col < dims.n) ? b[kb] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int p = 0; p < TILE; ++p) {
            acc += tile_a[threadIdx.y][p] * tile_b[p][threadIdx.x];
        }
        __syncthreads();
    }

    const int tail = full_tiles * TILE;
    if (tail < dims.k) {
        const int ka = tail + threadIdx.x;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < dims.m && ka < dims.k) ? a[row * dims.k + ka] : 0.0f;
        const int kb = (tail + threadIdx.y) * dims.n + col;
        tile_b[threadIdx.y][threadIdx.x] =
            (tail + threadIdx.y < dims.k && col < dims.n) ? b[kb] : 0.0f;
        __syncthreads();

        const int lim = dims.k - tail;
        for (int p = 0; p < lim; ++p) {
            acc += tile_a[threadIdx.y][p] * tile_b[p][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < dims.m && col < dims.n) {
        c[row * dims.n + col] = acc;
    }
}

// Дем bank conflicts: warp читает один и тот же столбец shared-массива, поток lane
// берёт строку lane. Без padding шаг строки равен 32 float — все 32 потока попадают
// в банк (lane*32 + col) mod 32 = col, т.е. 32-кратный конфликт. С padding шаг 33:
// банк (lane*33 + col) mod 32 = (lane + col) mod 32 — 32 разных банков за такт.
__global__ void BankDemo(int padded, int rows, int reps, float *__restrict__ out) {
    __shared__ float data_plain[64][32];
    __shared__ float data_padded[64][33];

    const int lane = threadIdx.x % 32;
    const int stride = padded ? 33 : 32;
    const float *base = padded ? &data_padded[0][0] : &data_plain[0][0];

    // Заполнение обеих разкладок (адресация линейная, конфликт не влияет).
    for (int idx = threadIdx.x; idx < 64 * 32; idx += 32) {
        const int r = idx / 32;
        const int cc = idx % 32;
        const float v = static_cast<float>(r * 32 + cc);
        data_plain[r][cc] = v;
        data_padded[r][cc] = v;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < reps; ++i) {
        // Поток lane читает base[((i + lane) % rows)*stride]: смещение строки зависит
        // от lane => шаг между потоками warp'а равен stride float.
        sum += base[((i + lane) % rows) * stride];
    }
    out[lane] = sum;
}

} // namespace

bool LaunchGemm(const char *mode, int tile, GemmDims dims, const float *d_a, const float *d_b,
                float *d_c, cudaStream_t stream) {
    if (mode[0] == 'n') { // naive
        const dim3 block(16, 16);
        const dim3 grid((dims.n + 15) / 16, (dims.m + 15) / 16);
        MatmulNaive<<<grid, block, 0, stream>>>(d_a, d_b, d_c, dims);
    } else if (tile == 32) {
        const dim3 block(32, 32);
        const dim3 grid((dims.n + 31) / 32, (dims.m + 31) / 32);
        MatmulTiled<32><<<grid, block, 0, stream>>>(d_a, d_b, d_c, dims);
    } else {
        const dim3 block(16, 16);
        const dim3 grid((dims.n + 15) / 16, (dims.m + 15) / 16);
        MatmulTiled<16><<<grid, block, 0, stream>>>(d_a, d_b, d_c, dims);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBankDemo(int mode_padded, int rows, int reps, float *d_out, cudaStream_t stream) {
    // Shared-массив объявлен статически внутри ядра (обе разкладки), поэтому
    // динамический smem при запуске не нужен.
    BankDemo<<<1, 32, 0, stream>>>(mode_padded, rows, reps, d_out);
    return cudaGetLastError() == cudaSuccess;
}
