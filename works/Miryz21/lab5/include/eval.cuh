// Lab 5: eval — загрузка чекпоинта, предсказания по датасету и список
// ошибок (exclusive scan + scatter на GPU).

#ifndef LAB5_EVAL_CUH_
#define LAB5_EVAL_CUH_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "net.cuh"

struct EvalRequest {
  std::string input;   // eval-датасет
  std::string output;  // файл предсказаний
  std::string errors_out;  // список ошибок; пусто — не записывать
  std::string checkpoint;  // путь к model.ckpt
};

// Код: 0 — успех, 1 — ошибка выполнения, 2 — ошибка входных данных или
// чекпоинта.
int RunEval(const EvalRequest &req);

// Forward по всему датасету кусками по eval_chunk; предсказания в порядке
// входа. pixels — хост-ба пикселей (stride 3072 байта на запись).
// Код: 0 — успех, 1 — ошибка CUDA.
int PredictDataset(Network &net, const std::uint8_t *pixels, std::size_t count,
                   std::vector<int> *preds);

#endif  // LAB5_EVAL_CUH_