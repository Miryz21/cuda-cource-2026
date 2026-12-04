// Публичный интерфейс ядер Lab 3: запуск фильтра Собеля в трёх режимах.
// Ядра определены в src/kernels.cu и наружу не видны — вызывающий код
// использует только эту хост-обёртку.

#ifndef LAB3_KERNELS_H_
#define LAB3_KERNELS_H_

#include <cuda_runtime.h>

#include <cstdint>

// Запускает оператор Собеля на изображении w×h (row-major, uint8):
// mode = "global" (чтение 3×3 из global memory),
//        "shared"  (тайл tile_w×tile_h + halo в shared memory),
//        "shared2" (то же, что shared, но поток считает два соседних ряда).
// tile_w/tile_h задают размер тайла и должны совпасть с одной из
// инстанцированных конфигураций (блок не более 1024 потоков):
// shared — (16,16), (16,32), (32,8), (32,16), (32,32), (64,8), (64,16),
// (128,8); shared2 — (32,32), (32,64), (64,16), (64,32), (128,16).
// На global-режиме тайловые параметры игнорируются. Возвращает false при
// неверных параметрах или ошибке запуска.
bool LaunchSobel(const char *mode, int tile_w, int tile_h, int w, int h,
                 const uint8_t *d_in, uint8_t *d_out, cudaStream_t stream);

#endif  // LAB3_KERNELS_H_
