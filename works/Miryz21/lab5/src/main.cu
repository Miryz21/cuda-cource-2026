// Lab 5: CLI-обвес и диспетч AlexNet-style CNN на CIFAR-100.
//
// Разбор аргументов (--input/--output/--mode/--seed/--errors-out/--augment/
// --help), контроль конфликтов выхода со входом и весами, диспетч по
// режимам. Коды возврата: 0 — успех, 1 — ошибка выполнения или записи
// результата, 2 — неверные аргументы или вход.

#include <sys/stat.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "config.h"
#include "data.cuh"

namespace {

struct Options {
  std::string input;
  std::string output;
  std::string errors_out;  // список ошибочных индексов (только eval)
  std::string mode = "eval";  // eval — режим по умолчанию (контракт CLI)
  TrainConfig config;  // параметры обучения; --seed правит config.seed
};

// Справка: аргументы, режимы, форматы, дефолты, коды возврата.
void PrintHelp() {
  std::cout
      << "Lab 5: AlexNet-style CNN на CIFAR-100 (5 свёрточных + 3 линейных "
         "слоя, LayerNorm).\n"
      << "Использование: ./submission --input <файл> --output <файл> "
         "[--mode train|eval] [--seed N] [--augment] [--errors-out <файл>]\n"
      << "Режимы:\n"
      << "  train — обучать с нуля на --input (бинарный CIFAR-100: запись "
         "3074 байта),\n"
      << "          weights сохранять в --output (model.ckpt, < 128 МиБ).\n"
      << "  eval  — режим по умолчанию: читать --input, загружать model.ckpt "
         "из каталога --input,\n"
      << "          писать предсказанные классы (0-99, по одному на строку "
         "в порядке входа) в --output.\n"
      << "--augment — аугментация crop+flip на GPU (только режим train).\n"
      << "--errors-out <файл> — записать индексы ошибочных изображений "
         "(только режим eval).\n"
      << "--seed N — зерно ГСЧ инициализации весов и тасовки батчей "
         "(по умолчанию "
      << default_seed << ").\n"
      << "Нормализация: (пиксель/255 - mean) / std, mean/std по каналам "
         "train-части.\n"
      << "Отсутствующий или пустой чекпоинт — ошибка входных данных (код 2). "
         "--output, указывающий на вход\n"
      << "или веса (в том числе через ссылку) — ошибка (код 1).\n"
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
  if (flag == "--augment") {
    opt.config.augment = true;
    return 0;
  }
  const bool need_value = flag == "--input" || flag == "--output" ||
                          flag == "--mode" || flag == "--seed" ||
                          flag == "--errors-out";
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
  } else if (flag == "--errors-out") {
    opt.errors_out = value;
  } else {  // --seed: значение пишем сами, без строгой валидации
    opt.config.seed =
        static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
  }
  return 0;
}

// Обязательные --input/--output, имя режима и совместимость флагов с режимом.
bool ValidateOptions(const Options &opt) {
  if (opt.input.empty() || opt.output.empty()) {
    std::cerr << "Обязательны --input и --output (--help покажет справку)\n";
    return false;
  }
  if (opt.mode != "train" && opt.mode != "eval") {
    std::cerr << "--mode: ожидалось train или eval\n";
    return false;
  }
  if (!opt.errors_out.empty() && opt.mode != "eval") {
    std::cerr << "--errors-out применим только в режиме eval\n";
    return false;
  }
  if (opt.config.augment && opt.mode != "train") {
    std::cerr << "--augment применим только в режиме train\n";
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

// Путь чекпоинта: model.ckpt в каталоге входного файла (строка 95 задания).
std::string CheckpointPath(const std::string &input) {
  return (std::filesystem::path(input).parent_path() / "model.ckpt").string();
}

// Канонический путь для сравнения конфликтов (разрешает символьные ссылки).
std::string CanonicalPath(const std::string &path) {
  std::error_code ec;
  const std::filesystem::path canon =
      std::filesystem::weakly_canonical(path, ec);
  return ec ? path : canon.string();
}

// Тот же файл: равные канонические пути либо равная пара (устройство, inode)
// — ловит жёсткие ссылки на разные пути.
bool SameFile(const std::string &a, const std::string &b) {
  if (CanonicalPath(a) == CanonicalPath(b)) {
    return true;
  }
  struct stat sa;
  struct stat sb;
  if (stat(a.c_str(), &sa) != 0 || stat(b.c_str(), &sb) != 0) {
    return false;
  }
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

// Контроль до открытия чего-либо на запись (строка 99 задания): --output не
// должен указывать на вход и (в eval) на веса, в том числе через ссылку;
// --errors-out не должен указывать на --output. Истина — конфликтов нет.
bool CheckOutputConflicts(const Options &opt) {
  std::vector<std::string> forbidden{opt.input};
  if (opt.mode == "eval") {
    forbidden.push_back(CheckpointPath(opt.input));
  }
  for (const std::string &target : {opt.output, opt.errors_out}) {
    if (target.empty()) {
      continue;
    }
    for (const std::string &bad : forbidden) {
      if (SameFile(target, bad)) {
        std::cerr << "конфликт: " << target << " указывает на " << bad << "\n";
        return false;
      }
    }
  }
  if (!opt.errors_out.empty() && SameFile(opt.errors_out, opt.output)) {
    std::cerr << "конфликт: --errors-out указывает на --output\n";
    return false;
  }
  return true;
}

// Обучение: загрузка датасета, затем цикл обучения (фазы 3-4). Каркас:
// проверка входа и сообщение; веса пока не пишутся.
int RunTrain(const Options &opt) {
  Dataset ds;
  if (LoadCifarDataset(opt.input, &ds) != 0) {
    std::cerr << "не удалось загрузить обучающий датасет: " << opt.input
              << "\n";
    return 2;
  }
  std::cout << "Обучение: " << ds.count << " примеров\n";
  std::cerr << "обучение пока не реализовано (каркас)\n";
  return 1;
}

// Чекпоинт: присутствие и непустота (полная проверка формата — с весами,
// фаза 4). Код: 0 — ок, 2 — отсутствует или пуст.
int CheckCheckpoint(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return 2;
  }
  in.seekg(0, std::ios::end);
  return in.tellg() == 0 ? 2 : 0;
}

// Eval: чтение входа, чекпоинт из его каталога, предсказания в --output.
// Веса не меняются.
int RunEval(const Options &opt) {
  Dataset ds;
  if (LoadCifarDataset(opt.input, &ds) != 0) {
    std::cerr << "не удалось загрузить eval-датасет: " << opt.input << "\n";
    return 2;
  }
  const std::string ckpt = CheckpointPath(opt.input);
  const int checked = CheckCheckpoint(ckpt);
  if (checked != 0) {
    std::cerr << "чекпоинт отсутствует или пуст: " << ckpt << "\n";
    return checked;
  }
  std::cerr << "eval пока не реализован (каркас)\n";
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
  if (!CheckOutputConflicts(opt)) {
    return 1;  // конфликт: выход на запись не открываем
  }
  // Диспетч: eval — и по умолчанию, и явный --mode eval (mode="eval" в
  // Options).
  if (opt.mode == "train") {
    return RunTrain(opt);
  }
  return RunEval(opt);
}