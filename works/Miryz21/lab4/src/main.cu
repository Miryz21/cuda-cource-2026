// Lab 4: CLI-обвес и training loop перцептрона 1->16->1 для sin(x).
//
// Разбор аргументов (--input/--output/--mode/--seed/--help) и диспетч по
// режимам. train: mini-batch SGD с тасовкой батчей, лог MSE каждые
// kLogEpochs эпох и финальный, чекпоинт (kParamCount float'ов, бинарно)
// в --output. eval: model.ckpt из каталога --input, предсказания
// в --output. Коды возврата: 0 — успех, 1 — ошибка выполнения или записи
// результата, 2 — неверные аргументы или вход.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "config.h"
#include "data.cuh"
#include "net.cuh"

namespace {

struct Options {
  std::string input;
  std::string output;
  std::string mode = "eval";  // eval — режим по умолчанию (контракт CLI)
  TrainConfig config;  // параметры обучения; --seed правит config.seed
  bool log_weights = false;  // снимки весов в stdout (отчёт; по умолчанию выкл)
};

// Период логирования MSE (в эпохах); финальный лог печатается всегда.
constexpr int kLogEpochs = 10;

// Справка: аргументы, режимы, форматы, seed по умолчанию, коды возврата.
void PrintHelp() {
  std::cout
      << "Lab 4: cuDNN-перцептрон для sin(x) на [-pi, pi] "
         "(1->16->1, tanh, линейный выход).\n"
      << "Использование: ./submission --input <файл> --output <файл> "
         "[--mode train|eval] [--seed N]\n"
      << "Режимы:\n"
      << "  train — читать из --input пары 'x y' (по одной на строку), "
         "обучать с нуля,\n"
      << "          сохранять веса в --output (model.ckpt, < 1 МиБ).\n"
      << "  eval  — режим по умолчанию: читать из --input по одному x на "
         "строку,\n"
      << "          загружать model.ckpt из каталога --input и писать "
         "предсказания в --output\n"
      << "          (по одному конечному числу на строку в порядке входа).\n"
      << "--seed N — зерно для инициализации весов и тасовки батчей "
         "(по умолчанию "
      << kDefaultSeed << ").\n"
      << "--log-weights — диагностика для отчёта: снимок весов каждые "
      << kLogEpochs << " эпох и финальный\n"
      << "          ('W <эпоха> v0 ... v48'); по умолчанию выкл.\n"
      << "Отсутствующий или пустой чекпоинт — ошибка входных данных (код 2).\n"
      << "Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные "
         "аргументы или вход.\n";
}

// Разбор одного флага; i — позиция флага, сдвигается на значение.
// Код возврата: 0 — продолжать, 2 — ошибка, 3 — запрошен --help.
int ParseOneArg(int &i, int argc, char **argv, Options &opt) {
  const std::string flag = argv[i];
  if (flag == "--help") {
    return 3;
  }
  if (flag == "--log-weights") {
    opt.log_weights = true;
    return 0;
  }
  const bool need_value = flag == "--input" || flag == "--output" ||
                          flag == "--mode" || flag == "--seed";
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
  } else if (flag == "--output") {
    opt.output = value;
  } else if (flag == "--mode") {
    opt.mode = value;
  } else {  // --seed: значение пишем сами, без строгой валидации
    opt.config.seed =
        static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
  }
  return 0;
}

// Обязательные --input/--output и имя режима из {train, eval}.
bool ValidateOptions(const Options &opt) {
  if (opt.input.empty() || opt.output.empty()) {
    std::cerr << "Обязательны --input и --output (--help покажет справку)\n";
    return false;
  }
  if (opt.mode != "train" && opt.mode != "eval") {
    std::cerr << "--mode: ожидалось train или eval\n";
    return false;
  }
  return true;
}

// Разбор аргументов. Код возврата: 0 — ок, 2 — неверные аргументы,
// 3 — запрошен --help.
int ParseArgs(int argc, char **argv, Options &opt) {
  for (int i = 1; i < argc; ++i) {
    const int rc = ParseOneArg(i, argc, argv, opt);
    if (rc != 0) {
      return rc;  // --help (3) или ошибка (2) — выходим немедленно
    }
  }
  if (!ValidateOptions(opt)) {
    return 2;
  }
  return 0;
}

// Путь чекпоинта: model.ckpt в каталоге входного файла (строка 55 задания).
std::string CheckpointPath(const std::string &input) {
  return (std::filesystem::path(input).parent_path() / "model.ckpt").string();
}

// Контроль: суммарный размер сегментов должен равняться kParamCount.
static_assert(kInputDim * kHiddenDim + kHiddenDim + kHiddenDim * kOutputDim +
                      kOutputDim ==
                  kParamCount,
              "размеры сегментов должны соответствовать kParamCount");

// Перенос параметров между сетью и буфером: 4 сегмента в фиксированном
// порядке (hidden.w, hidden.b, out.w, out.b). Порядок аргументов
// cudaMemcpy(dst, src) зависит от kind: для H2D dst — устройство,
// для D2H dst — хост.
// Код: 0 — успех, 1 — ошибка CUDA.
int TransferParams(const Network &net, std::vector<float> &params,
                   cudaMemcpyKind kind) {
  const int sizes[4] = {kInputDim * kHiddenDim, kHiddenDim,
                        kHiddenDim * kOutputDim, kOutputDim};
  float *bufs[4] = {net.hidden.w.Get(), net.hidden.b.Get(), net.out.w.Get(),
                    net.out.b.Get()};
  const bool h2d = kind == cudaMemcpyHostToDevice;
  size_t off = 0;
  for (int s = 0; s < 4; ++s) {
    float *dst = h2d ? bufs[s] : params.data() + off;
    const float *src = h2d ? params.data() + off : bufs[s];
    CUDA_CHECK_R(cudaMemcpy(dst, src, sizes[s] * sizeof(float), kind), 1);
    off += sizes[s];
  }
  return 0;
}

// Чекпоинт: kParamCount float'ов бинарно (196 байт < 1 МиБ), фиксированный
// порядок сегментов. Запись: open -> write -> close -> проверка (flush).
int SaveCheckpoint(const Network &net, const std::string &path) {
  std::vector<float> params(kParamCount);
  if (TransferParams(net, params, cudaMemcpyDeviceToHost) != 0) {
    return 1;
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    std::cerr << "не удалось открыть чекпоинт для записи: " << path << "\n";
    return 1;
  }
  out.write(reinterpret_cast<const char *>(params.data()),
            static_cast<std::streamsize>(params.size() * sizeof(float)));
  out.close();
  if (!out) {
    std::cerr << "ошибка записи чекпоинта: " << path << "\n";
    return 1;
  }
  return 0;
}

// Загрузка чекпоинта в сеть. Код: 0 — успех; 2 — файл отсутствует, пуст
// или не ровно kParamCount float'ов (ошибка входных данных); 1 — ошибка CUDA.
int LoadCheckpoint(Network &net, const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return 2;
  }
  std::vector<float> params(kParamCount);
  in.read(reinterpret_cast<char *>(params.data()),
          static_cast<std::streamsize>(params.size() * sizeof(float)));
  // Ровно 196 байт: обрыв (failbit) или лишние байты (чужой файл) — отказ.
  if (!in || in.peek() != std::ios::traits_type::eof()) {
    return 2;
  }
  return TransferParams(net, params, cudaMemcpyHostToDevice);
}

// MSE датасета: дополнительный проход Forward+Loss БЕЗ обновления весов.
// D2H loss каждого батча — точка синхронизации GPU (строка 38 задания).
// Взвешивание loss*batch.size и деление на ds.count даёт точное среднее
// по датасету с учётом хвостового батча. Код: 0 — успех, 1 — ошибка.
int EpochMse(const Network &net, const Dataset &ds, int batch_size,
             double *mse) {
  DeviceBuffer d_loss(1);
  const int batches = BatchCount(ds.count, batch_size);
  double weighted = 0.0;
  for (int i = 0; i < batches; ++i) {
    const Batch batch = GetBatch(ds, i, batch_size);
    if (Forward(net, batch) != 0 || Loss(net, batch, d_loss.Get()) != 0) {
      return 1;
    }
    float loss = 0.0f;
    CUDA_CHECK_R(
        cudaMemcpy(&loss, d_loss.Get(), sizeof(float), cudaMemcpyDeviceToHost),
        1);
    weighted += static_cast<double>(loss) * batch.size;
  }
  *mse = weighted / ds.count;
  return 0;
}

// Стартовое сообщение обучения: данные, гиперпараметры, путь чекпоинта.
void PrintTrainStart(int count, const TrainConfig &cfg,
                     const std::string &ckpt_path) {
  std::cout << "Обучение: " << count << " точек, батч " << cfg.batch_size
            << " (" << BatchCount(count, cfg.batch_size)
            << " батчей на эпоху), эпох " << cfg.epochs << ", lr "
            << cfg.learning_rate << ", seed " << cfg.seed << "\n"
            << "Лог MSE каждые " << kLogEpochs
            << " эпох; чекпоинт: " << ckpt_path << "\n";
}

// Строка лога одной эпохи (stdout).
void LogEpoch(int epoch, int total, double mse) {
  std::cout << "Эпоха " << epoch << "/" << total << ": MSE=" << mse << "\n";
}

// Снимок весов для отчёта: строка 'W <tag> v0 ... v48' (порядок сегментов
// SgdKernel). D2H-копия синхронизирует GPU — вызывается только при
// --log-weights, в штатном режиме цикл обучения не трогает. Ошибку печати
// CUDA_CHECK_VOID сам: деструкторный паттерн common.cuh, код не нужен.
void LogWeights(const Network &net, int tag) {
  std::vector<float> w(kParamCount);
  CUDA_CHECK_VOID(cudaMemcpy(w.data(), net.hidden.w.Get(),
                             kInputDim * kHiddenDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(w.data() + kInputDim * kHiddenDim,
                             net.hidden.b.Get(), kHiddenDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(
      w.data() + kInputDim * kHiddenDim + kHiddenDim, net.out.w.Get(),
      kHiddenDim * kOutputDim * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK_VOID(cudaMemcpy(w.data() + kParamCount - kOutputDim,
                             net.out.b.Get(), kOutputDim * sizeof(float),
                             cudaMemcpyDeviceToHost));
  std::printf("W %d", tag);
  for (float v : w) {
    std::printf(" %.9e", v);
  }
  std::printf("\n");
}

// Обучение: загрузка датасета, инициализация весов, цикл эпох с тасовкой
// батчей (mt19937 от seed), на каждый батч Forward->Backward->SgdStep
// (хвостовой батч — фактический размер из GetBatch), лог, чекпоинт
// в --output.
int RunTrain(const Options &opt) {
  Dataset ds;
  if (!LoadTrainDataset(opt.input, ds)) {
    std::cerr << "не удалось загрузить обучающий датасет: " << opt.input
              << "\n";
    return 2;
  }
  const TrainConfig &cfg = opt.config;
  Network net;
  if (Init(net, cfg.batch_size) != 0 || InitRandomWeights(net, cfg.seed) != 0) {
    return 1;
  }
  PrintTrainStart(ds.count, cfg, opt.output);
  std::vector<int> order(
      static_cast<size_t>(BatchCount(ds.count, cfg.batch_size)));
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 gen(cfg.seed);
  for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
    // Состояние весов перед обновлениями эпохи; срез каждые kLogEpochs эпох
    // (срез эпохи 1 — инициализация: точка старта пути на ландшафте).
    if (opt.log_weights && (epoch - 1) % kLogEpochs == 0) {
      LogWeights(net, epoch);
    }
    std::shuffle(order.begin(), order.end(), gen);
    for (const int idx : order) {
      const Batch batch = GetBatch(ds, idx, cfg.batch_size);
      if (Forward(net, batch) != 0 || Backward(net, batch) != 0 ||
          SgdStep(net, cfg.learning_rate) != 0) {
        return 1;
      }
    }
    if (epoch % kLogEpochs == 0 || epoch == cfg.epochs) {
      double mse = 0.0;
      if (EpochMse(net, ds, cfg.batch_size, &mse) != 0) {
        return 1;
      }
      LogEpoch(epoch, cfg.epochs, mse);
    }
  }
  // Финальное состояние весов (после последнего обновления).
  if (opt.log_weights) {
    LogWeights(net, cfg.epochs);
  }
  return SaveCheckpoint(net, opt.output);
}

// Eval: чтение x из --input, чекпоинт из его каталога, один Forward по
// всему датасету, предсказания в --output: по одному конечному числу на
// строку в порядке входа (строка 55 задания). Веса не меняются.
int RunEval(const Options &opt) {
  Dataset ds;
  if (!LoadEvalDataset(opt.input, ds)) {
    std::cerr << "не удалось загрузить eval-датасет: " << opt.input << "\n";
    return 2;
  }
  const std::string ckpt = CheckpointPath(opt.input);
  Network net;
  if (Init(net, ds.count) != 0) {
    return 1;
  }
  const int loaded = LoadCheckpoint(net, ckpt);
  if (loaded != 0) {
    if (loaded == 2) {
      std::cerr << "чекпоинт отсутствует или повреждён: " << ckpt << "\n";
    }
    return loaded;
  }
  const Batch all{ds.x.Get(), nullptr, ds.count};
  if (Forward(net, all) != 0) {
    return 1;
  }
  std::vector<float> pred(static_cast<size_t>(ds.count));
  // Точка синхронизации: D2H-копирование ждёт завершения Forward.
  CUDA_CHECK_R(cudaMemcpy(pred.data(), net.pred.Get(), ds.count * sizeof(float),
                          cudaMemcpyDeviceToHost),
               1);
  std::ofstream out(opt.output);
  if (!out) {
    std::cerr << "не удалось открыть файл предсказаний: " << opt.output << "\n";
    return 1;
  }
  out << std::setprecision(9);
  for (size_t i = 0; i < pred.size(); ++i) {
    if (!std::isfinite(pred[i])) {
      std::cerr << "предсказание не конечно: строка " << (i + 1) << "\n";
      return 1;
    }
    out << pred[i] << "\n";
  }
  out.close();  // flush; ошибки записи ловим проверкой ниже
  if (!out) {
    std::cerr << "ошибка записи предсказаний: " << opt.output << "\n";
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  const int parsed = ParseArgs(argc, argv, opt);
  if (parsed == 3) {  // запрошен --help
    PrintHelp();
    return 0;
  }
  if (parsed != 0) {  // неверные аргументы/вход
    return parsed;
  }
  // Диспетч: eval — и по умолчанию, и явный --mode eval (mode="eval" в
  // Options).
  if (opt.mode == "train") {
    return RunTrain(opt);
  }
  return RunEval(opt);
}
