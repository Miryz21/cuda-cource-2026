// Lab 5: подготовка батча — выборка из датасета, нормализация и аугментация.
//
// Нормализация: (пиксель/255 - mean) / std по каналам (константы config.h).
// Аугментация (только train): случайный crop 32x32 из поля 40x40 (пад 4 по
// каждой стороне) и горизонтальный flip; решения на батч принимает хост
// (зерно ГСЧ), ядро только применяет готовые смещения.

#ifndef LAB5_PREPARE_CUH_
#define LAB5_PREPARE_CUH_

#include <cstddef>
#include <cstdint>

// pixels — device-буфер пикселей (stride 3072 байта на запись, R/G/B
// плоскостями); out — device-буфер batch*3*32*32 float в NCHW.
// indices (batch int) — номера записей датасета; nullptr — единичная выборка.
// augs (batch*3 int: dy, dx, flip) — параметры crop+flip; nullptr — без
// аугментации. augment должен совпадать с наличием augs. dy/dx — 0..2*crop_pad.
// Код: 0 — успех, 1 — ошибка CUDA.
constexpr int crop_pad = 4;  // пад поля crop'а: 32x32 внутри 40x40

int PrepareBatch(const std::uint8_t *pixels, const int *indices,
                 const int *augs, bool augment, std::size_t batch, float *out);

#endif  // LAB5_PREPARE_CUH_