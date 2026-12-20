// Lab 4: CLI-обвес перцептрона 1->16->1 для sin(x).
//
// Разбор аргументов (--input/--output/--mode/--seed/--help) и диспетч по
// режимам. RunTrain/RunEval — заглушки; реальная логика добавится на
// следующих шагах. Коды возврата: 0 — успех, 1 — ошибка выполнения,
// 2 — неверные аргументы или вход.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "config.h"

namespace {

struct Options {
  std::string input;
  std::string output;
  std::string mode = "eval";  // eval — режим по умолчанию (контракт CLI)
  TrainConfig config;  // параметры обучения; --seed правит config.seed
};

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

// Заглушка режима train: чтение пар 'x y', обучение, сохранение весов.
// Тело появится на следующих шагах (data.cu, слои, чекпоинт).
int RunTrain(const Options &opt) {
  std::cerr << "train: ещё не реализовано (input=" << opt.input
            << ", seed=" << opt.config.seed << ")\n";
  return 1;
}

// Заглушка режима eval: чтение x, загрузка весов, запись предсказаний.
int RunEval(const Options &opt) {
  std::cerr << "eval: ещё не реализовано (input=" << opt.input
            << ", output=" << opt.output << ")\n";
  return 1;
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
