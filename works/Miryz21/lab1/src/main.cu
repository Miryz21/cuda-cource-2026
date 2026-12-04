// Lab 1: CLI-обвес над ядрами из src/kernels.cu.
//
// Читает вход «N alpha», затем N пар «x y»; гоняет на GPU add, SAXPY
// (alpha*x+y) и ReLU в режиме coalesced/noncoalesced; меряет CUDA events
// H2D / ядро / D2H / полный цикл; сверяет с CPU и пишет в --output для каждой
// пары строку «x+y alpha*x+y max(0,x)» — только числа, без заголовков, 9
// значащих цифр. Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные
// аргументы или вход.

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "kernels.h"

// Проверка CUDA-вызова с выходом из функции заданным значением (в main — 1,
// в bool — false).
#define CUDA_CHECK(call) CUDA_CHECK_R((call), 1)
#define CUDA_CHECK_R(call, retval)                                                  \
  do {                                                                              \
    cudaError_t err_ = (call);                                                      \
    if (err_ != cudaSuccess) {                                                      \
      std::cerr << "CUDA ошибка: " << cudaGetErrorString(err_) << " (строка " \
                << __LINE__ << ")\n";                                               \
      return retval;                                                                \
    }                                                                               \
  } while (0)

namespace {

void PrintHelp() {
  std::cout << "Lab 1: сложение векторов, SAXPY и ReLU на GPU.\n"
               "Использование: ./submission --input <путь> --output <путь> "
               "[--mode coalesced|noncoalesced] [--block 1..1024] "
               "[--repeat n]\n"
               "Вход: первая строка «N alpha», далее N строк «x y» (float). "
               "Выход: для каждой пары строка «x+y alpha*x+y max(0,x)», "
               "без заголовков, 9 значащих цифр.\n"
               "Режимы доступа: coalesced — поток берёт элемент i = "
               "blockIdx*blockDim+threadIdx; noncoalesced — "
               "j = threadIdx*gridDim+blockIdx (шаг потоков warp равен "
               "grid).\n"
               "По умолчанию: coalesced, block=256, repeat=10.\n"
               "Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные "
               "аргументы.\n";
}

// Разобранные параметры командной строки.
struct Options {
  std::string in_path, out_path, mode = "coalesced";
  int block = 256;
  int repeat = 10;
};

// Строка v — число (по аналогии со strtod: непустой хвост до '\0')?
bool IsNumber(const std::string &v) {
  char *end = nullptr;
  std::strtod(v.c_str(), &end);
  return end != v.c_str() && *end == '\0';
}

// Флаг, требующий значения: --input/--output/--mode/--block/--repeat.
// rc=2 при отсутствии или нечисловом значении.
int ReadFlagValue(int &i, int argc, char **argv, const std::string &flag,
                  Options &opt) {
  if (i + 1 >= argc) {
    std::cerr << flag << ": требуется значение\n";
    return 2;
  }
  const std::string v = argv[++i];
  if (flag == "--input") {
    opt.in_path = v;
    return 0;
  }
  if (flag == "--output") {
    opt.out_path = v;
    return 0;
  }
  if (flag == "--mode") {
    opt.mode = v;
    return 0;
  }
  if (!IsNumber(v)) {
    std::cerr << flag << ": требуется число\n";
    return 2;
  }
  if (flag == "--block") {
    opt.block = std::atoi(v.c_str());
  } else {
    opt.repeat = std::atoi(v.c_str());
  }
  return 0;
}

// Проверка разобранных значений; rc=2 при нарушении.
int ValidateOptions(const Options &opt) {
  if (opt.mode != "coalesced" && opt.mode != "noncoalesced") {
    std::cerr << "--mode: ожидается coalesced|noncoalesced\n";
    return 2;
  }
  if (opt.in_path.empty() || opt.out_path.empty()) {
    std::cerr << "Требуется --input <путь> --output <путь> (см. --help)\n";
    return 2;
  }
  if (opt.block < 1 || opt.block > 1024 || opt.repeat < 1) {
    std::cerr << "--block: 1..1024, --repeat: >= 1\n";
    return 2;
  }
  return 0;
}

// Разбор аргументов; rc=0/2; help=true при --help/-h (rc=0).
int ParseArgs(int argc, char **argv, Options &opt, bool &help) {
  help = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--input" || flag == "--output" || flag == "--mode" ||
        flag == "--block" || flag == "--repeat") {
      const int rc = ReadFlagValue(i, argc, argv, flag, opt);
      if (rc != 0) {
        return rc;
      }
    } else if (flag == "--help" || flag == "-h") {
      help = true;
      return 0;
    } else {
      std::cerr << "Неизвестный аргумент: " << flag << " (см. --help)\n";
      return 2;
    }
  }
  return ValidateOptions(opt);
}

// Читает «N alpha» и N пар «x y» (float). false — некорректный вход (rc=2).
bool ReadInput(const std::string &path, int &n, float &alpha,
               std::vector<float> &x, std::vector<float> &y) {
  std::ifstream in(path);
  long count = 0;
  double a = 0.0;
  if (!(in >> count >> a) || count < 0 || count > INT32_MAX) {
    std::cerr << "Некорректный вход " << path
              << ": ожидалась первая строка «N alpha»\n";
    return false;
  }
  n = static_cast<int>(count);
  alpha = static_cast<float>(a);
  x.resize(n);
  y.resize(n);
  for (int i = 0; i < n; ++i) {
    if (!(in >> x[i] >> y[i])) {
      std::cerr << path << ": ожидалось 2N=" << 2LL * n
                << " чисел, обрыв на паре " << i << "\n";
      return false;
    }
  }
  return true;
}

// Хост-массивы: входы x, y и результаты трёх операций.
struct HostData {
  std::vector<float> x, y, add, saxpy, relu;
};

// Выход по контракту: на пару строка «x+y alpha*x+y max(0,x)», только числа,
// 9 значащих цифр, без заголовков.
void WriteResults(std::ofstream &out, int n, const HostData &host) {
  out << std::setprecision(9);
  for (int i = 0; i < n; ++i) {
    out << host.add[i] << ' ' << host.saxpy[i] << ' ' << host.relu[i] << '\n';
  }
}

float MedianOf(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size() / 2;
  return v.empty() ? 0.0f : (v.size() % 2 ? v[m] : (v[m - 1] + v[m]) * 0.5f);
}

// Ресурсы на GPU: два входных буфера, общий выходной, поток.
struct GpuContext {
  float *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
  cudaStream_t stream = nullptr;
};

bool SetupGpu(size_t bytes, GpuContext &gpu) {
  CUDA_CHECK_R(cudaMalloc(&gpu.d_x, bytes), false);
  CUDA_CHECK_R(cudaMalloc(&gpu.d_y, bytes), false);
  CUDA_CHECK_R(cudaMalloc(&gpu.d_out, bytes), false);
  CUDA_CHECK_R(cudaStreamCreate(&gpu.stream), false);
  return true;
}

void DestroyGpu(GpuContext &gpu) {
  cudaFree(gpu.d_x);
  cudaFree(gpu.d_y);
  cudaFree(gpu.d_out);
  if (gpu.stream != nullptr) {
    cudaStreamDestroy(gpu.stream);
  }
}

// События конвейера; освобождение — в деструкторе.
struct Events {
  cudaEvent_t ev[6];
  ~Events() {
    for (cudaEvent_t &e : ev) {
      cudaEventDestroy(e);
    }
  }
};

bool CreateEvents(cudaEvent_t ev[6]) {
  for (int k = 0; k < 6; ++k) {
    CUDA_CHECK_R(cudaEventCreate(&ev[k]), false);
  }
  return true;
}

// Один проход конвейера add -> saxpy -> relu; события ev[0..5]:
// H2D (ev0->ev1), add(ядро) (ev1->ev2), saxpy(ядро+коп add) (ev2->ev3),
// relu(ядро+коп saxpy) (ev3->ev4), D2H(коп relu) (ev4->ev5).
struct Pipeline {
  const Options &opt;
  float alpha;
  int n;
  size_t bytes;
  HostData &host;
  GpuContext &gpu;
  cudaEvent_t *ev;
};

// Запуск ядра стадии конвейера: op = "add" | "saxpy" | "relu".
bool LaunchStage(const Pipeline &p, const char *op) {
  if (!LaunchOp(op, p.opt.mode.c_str(), p.opt.block, p.n, p.alpha, p.gpu.d_x,
                p.gpu.d_y, p.gpu.d_out, p.gpu.stream)) {
    std::cerr << "Ошибка запуска ядра " << op << "\n";
    return false;
  }
  return true;
}

bool TransferIn(const Pipeline &p) {
  CUDA_CHECK_R(cudaEventRecord(p.ev[0], p.gpu.stream), false);
  CUDA_CHECK_R(cudaMemcpyAsync(p.gpu.d_x, p.host.x.data(), p.bytes,
                               cudaMemcpyHostToDevice, p.gpu.stream),
               false);
  CUDA_CHECK_R(cudaMemcpyAsync(p.gpu.d_y, p.host.y.data(), p.bytes,
                               cudaMemcpyHostToDevice, p.gpu.stream),
               false);
  CUDA_CHECK_R(cudaEventRecord(p.ev[1], p.gpu.stream), false);
  return true;
}

// Стадия: ядро, событие ev[ev_idx], затем D2H-коп результата в dst и ev[+1].
bool RunStage(const Pipeline &p, const char *op, int ev_idx,
              std::vector<float> &dst) {
  if (!LaunchStage(p, op)) {
    return false;
  }
  CUDA_CHECK_R(cudaEventRecord(p.ev[ev_idx], p.gpu.stream), false);
  CUDA_CHECK_R(cudaMemcpyAsync(dst.data(), p.gpu.d_out, p.bytes,
                               cudaMemcpyDeviceToHost, p.gpu.stream),
               false);
  CUDA_CHECK_R(cudaEventRecord(p.ev[ev_idx + 1], p.gpu.stream), false);
  return true;
}

// Полный проход: H2D, три стадии, ожидание копии relu.
bool RunIteration(const Pipeline &p) {
  const bool done = TransferIn(p) && RunStage(p, "add", 2, p.host.add) &&
                    RunStage(p, "saxpy", 3, p.host.saxpy) &&
                    RunStage(p, "relu", 4, p.host.relu);
  if (!done) {
    return false;
  }
  CUDA_CHECK_R(cudaEventSynchronize(p.ev[5]), false);
  return true;
}

// Замер интервала между событиями (мс) и запись в t.
void AppendInterval(cudaEvent_t from, cudaEvent_t to, std::vector<float> &t) {
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, from, to);
  t.push_back(ms);
}

// Шесть интервалов прогона: H2D, add, saxpy+коп, relu+коп, D2H, полный цикл.
void CollectIntervals(const Pipeline &p, std::vector<float> t[6]) {
  AppendInterval(p.ev[0], p.ev[1], t[0]);
  AppendInterval(p.ev[1], p.ev[2], t[1]);
  AppendInterval(p.ev[2], p.ev[3], t[2]);
  AppendInterval(p.ev[3], p.ev[4], t[3]);
  AppendInterval(p.ev[4], p.ev[5], t[4]);
  AppendInterval(p.ev[0], p.ev[5], t[5]);
}

// Прогон конвейера: 1 прогрев + repeat замеров. Медианы шести интервалов
// (мс) — в meds[0..5].
bool TimePipeline(const Options &opt, float alpha, HostData &host,
                  GpuContext &gpu, std::vector<float> &meds) {
  Events events;
  if (!CreateEvents(events.ev)) {
    return false;
  }
  const int n = static_cast<int>(host.x.size());
  Pipeline p{opt,  alpha, n,        host.x.size() * sizeof(float),
             host, gpu,   events.ev};
  std::vector<float> t[6];
  for (int r = 0; r <= opt.repeat; ++r) {
    if (!RunIteration(p)) {
      return false;
    }
    if (r > 0) {
      CollectIntervals(p, t);
    }
  }
  meds.clear();
  for (int k = 0; k < 6; ++k) {
    meds.push_back(MedianOf(t[k]));
  }
  return true;
}

// CPU-сверка (эталон: x+y, alpha*x+y, max(x,0)). Допуск atol + rtol*|ref|:
// на GPU saxpy идёт через FMA, расхождение пропорционально величине.
// max_err[3] — максимальные абсолютные отклонения по add/saxpy/relu.
bool VerifyResults(float alpha, const HostData &host, double max_err[3]) {
  const int n = static_cast<int>(host.x.size());
  const double tol = 1e-5, rtol = 1e-5;
  bool ok = true;
  for (int i = 0; i < n; ++i) {
    const double ref[3] = {host.x[i] + host.y[i], alpha * host.x[i] + host.y[i],
                           std::max(static_cast<double>(host.x[i]), 0.0)};
    const float *got[3] = {host.add.data(), host.saxpy.data(),
                           host.relu.data()};
    for (int k = 0; k < 3; ++k) {
      const double d = std::fabs(got[k][i] - ref[k]);
      max_err[k] = std::max(max_err[k], d);
      if (d > tol + rtol * std::fabs(ref[k])) {
        ok = false;
      }
    }
  }
  return ok;
}

// Сводный отчёт в stdout: конфигурация, медианы интервалов, максимумы ошибок.
void Report(const std::string &cfg, const std::vector<float> &meds,
            const double max_err[3], bool ok) {
  std::cout << std::fixed << std::setprecision(4) << cfg << "\n"
            << "медианы, мс: H2D=" << meds[0] << " add(ядро)=" << meds[1]
            << " saxpy(ядро+коп)=" << meds[2] << " relu(ядро+коп)=" << meds[3]
            << " D2H(коп relu)=" << meds[4] << " полный цикл=" << meds[5]
            << "\n"
            << std::scientific << "max|ошибка| add=" << max_err[0]
            << " saxpy=" << max_err[1] << " relu=" << max_err[2]
            << " (atol 1e-05 + rtol 1e-05*|ref|) — "
            << (ok ? "OK" : "РАСХОЖДЕНИЕ") << "\n"
            << "выделение памяти (3 буфера) в полный цикл не входит\n";
}

// Полный цикл: вход, GPU-часть, сверка, запись результата, отчёт.
// Код возврата совпадает с контрактом: 0/1/2.
int RunLab1(const Options &opt) {
  int n = 0;
  float alpha = 0.0f;
  HostData host;
  if (!ReadInput(opt.in_path, n, alpha, host.x, host.y)) {
    return 2;
  }
  std::ofstream out(opt.out_path);
  if (!out) {
    std::cerr << "Не удалось открыть выходной файл: " << opt.out_path << "\n";
    return 1;
  }
  host.add.resize(n);
  host.saxpy.resize(n);
  host.relu.resize(n);
  if (n == 0) {  // Пустой вход: пустой файл, ядра не запускаем.
    std::cout << "n=0: пустой выходной файл, ядра не запускались.\n";
    return 0;
  }
  GpuContext gpu;
  if (!SetupGpu(static_cast<size_t>(n) * sizeof(float), gpu)) {
    return 1;
  }
  std::vector<float> meds;
  const bool ran = TimePipeline(opt, alpha, host, gpu, meds);
  DestroyGpu(gpu);
  if (!ran) {
    return 1;
  }
  double max_err[3] = {0.0, 0.0, 0.0};
  const bool ok = VerifyResults(alpha, host, max_err);
  WriteResults(out, n, host);
  std::ostringstream cfg;
  cfg << "mode=" << opt.mode << " n=" << n << " alpha=" << alpha
      << " block=" << opt.block << " grid=" << (n + opt.block - 1) / opt.block;
  Report(cfg.str(), meds, max_err, ok);
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  bool help = false;
  const int rc = ParseArgs(argc, argv, opt, help);
  if (help) {
    PrintHelp();
    return 0;
  }
  if (rc != 0) {
    return rc;
  }
  return RunLab1(opt);
}
