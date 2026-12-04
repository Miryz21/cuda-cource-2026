// Lab 1: CLI-обвес над ядрами из src/kernels.cu.
//
// Читает n пар «a b», гоняет на GPU add, SAXPY (alpha*a+b) и ReLU в режиме
// coalesced/noncoalesced, меряет CUDA events H2D / ядро / D2H / полный цикл,
// сверяет с CPU и пишет секции add, saxpy, relu в --output.
// Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные аргументы.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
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
               "[--mode coalesced|noncoalesced] [--alpha f] [--block "
               "1..1024] [--repeat n]\n"
               "Вход: строка n, далее n строк «a b» (float). Выход: секции "
               "add, saxpy, relu.\n"
               "Режимы доступа: coalesced — поток берёт элемент i = "
               "blockIdx*blockDim+threadIdx; noncoalesced — "
               "j = threadIdx*gridDim+blockIdx (шаг потоков warp равен "
               "grid).\n"
               "По умолчанию: coalesced, alpha=2.0, block=256, repeat=10.\n"
               "Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные "
               "аргументы.\n";
}

bool ReadInput(const std::string& path, std::vector<float>& a,
               std::vector<float>& b) {
  std::ifstream in(path);
  long n = 0;
  if (!(in >> n) || n < 0 || n > INT32_MAX) {
    std::cerr << "Некорректный входной файл: " << path << "\n";
    return false;
  }
  a.resize(n);
  b.resize(n);
  for (long i = 0; i < n; ++i) {
    if (!(in >> a[i] >> b[i])) {
      std::cerr << path << ": ожидалось 2n=" << 2 * n << " чисел, обрыв на "
                << i << "\n";
      return false;
    }
  }
  return true;
}

void WriteSection(std::ofstream& out, const char* name,
                  const std::vector<float>& v) {
  out << name << "\n" << std::setprecision(9);
  for (size_t i = 0; i < v.size(); ++i) {
    out << v[i] << (i + 1 < v.size() ? ' ' : '\n');
  }
}

float MedianOf(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size() / 2;
  return v.empty() ? 0.0f : (v.size() % 2 ? v[m] : (v[m - 1] + v[m]) * 0.5f);
}

// Разобранные параметры командной строки.
struct Options {
  std::string in_path, out_path, mode = "coalesced";
  float alpha = 2.0f;
  int block = 256;
  int repeat = 10;
};

// Строка v — число (по аналогии со strtod: непустой хвост до '\0')?
bool IsNumber(const std::string& v) {
  char* end = nullptr;
  std::strtod(v.c_str(), &end);
  return end != v.c_str() && *end == '\0';
}

// Флаг, требующий значения: --input/--output/--mode/--alpha/--block/--repeat.
// rc=2 при отсутствии или нечисловом значении.
int ReadFlagValue(int& i, int argc, char** argv, const std::string& flag,
                  Options& opt) {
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
  if (flag == "--alpha") {
    opt.alpha = std::strtof(v.c_str(), nullptr);
  } else if (flag == "--block") {
    opt.block = std::atoi(v.c_str());
  } else {
    opt.repeat = std::atoi(v.c_str());
  }
  return 0;
}

// Проверка разобранных значений; rc=2 при нарушении.
int ValidateOptions(const Options& opt) {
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
int ParseArgs(int argc, char** argv, Options& opt, bool& help) {
  help = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--input" || flag == "--output" || flag == "--mode" ||
        flag == "--alpha" || flag == "--block" || flag == "--repeat") {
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

// Ресурсы на GPU: два входных буфера, общий выходной, поток.
struct GpuContext {
  float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
  cudaStream_t stream = nullptr;
};

bool SetupGpu(size_t bytes, GpuContext& ctx) {
  CUDA_CHECK_R(cudaMalloc(&ctx.d_a, bytes), false);
  CUDA_CHECK_R(cudaMalloc(&ctx.d_b, bytes), false);
  CUDA_CHECK_R(cudaMalloc(&ctx.d_out, bytes), false);
  CUDA_CHECK_R(cudaStreamCreate(&ctx.stream), false);
  return true;
}

void DestroyGpu(GpuContext& ctx) {
  cudaFree(ctx.d_a);
  cudaFree(ctx.d_b);
  cudaFree(ctx.d_out);
  if (ctx.stream != nullptr) {
    cudaStreamDestroy(ctx.stream);
  }
}

// Запуск ядра стадии конвейера: op = "add" | "saxpy" | "relu".
bool LaunchStage(const char* op, const Options& opt, int n, GpuContext& ctx) {
  if (!LaunchOp(op, opt.mode.c_str(), opt.block, n, opt.alpha, ctx.d_a, ctx.d_b,
                ctx.d_out, ctx.stream)) {
    std::cerr << "Ошибка запуска ядра " << op << "\n";
    return false;
  }
  return true;
}

// Замер интервала между событиями (мс) и запись в t.
void AppendInterval(cudaEvent_t from, cudaEvent_t to, std::vector<float>& t) {
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, from, to);
  t.push_back(ms);
}

// Один проход конвейера add -> saxpy -> relu с событиями ev[0..5]:
// H2D (ev0->ev1), add(ядро) (ev1->ev2), saxpy(ядро+коп add) (ev2->ev3),
// relu(ядро+коп saxpy) (ev3->ev4), D2H(коп relu) (ev4->ev5).
bool RunIteration(const Options& opt, int n, const std::vector<float>& h_a,
                  const std::vector<float>& h_b, std::vector<float>& h_add,
                  std::vector<float>& h_saxpy, std::vector<float>& h_relu,
                  GpuContext& ctx, cudaEvent_t* ev) {
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  CUDA_CHECK_R(cudaEventRecord(ev[0], ctx.stream), false);
  CUDA_CHECK_R(cudaMemcpyAsync(ctx.d_a, h_a.data(), bytes,
                               cudaMemcpyHostToDevice, ctx.stream),
               false);
  CUDA_CHECK_R(cudaMemcpyAsync(ctx.d_b, h_b.data(), bytes,
                               cudaMemcpyHostToDevice, ctx.stream),
               false);
  CUDA_CHECK_R(cudaEventRecord(ev[1], ctx.stream), false);
  if (!LaunchStage("add", opt, n, ctx)) {
    return false;
  }
  CUDA_CHECK_R(cudaEventRecord(ev[2], ctx.stream), false);
  CUDA_CHECK_R(cudaMemcpyAsync(h_add.data(), ctx.d_out, bytes,
                               cudaMemcpyDeviceToHost, ctx.stream),
               false);
  if (!LaunchStage("saxpy", opt, n, ctx)) {
    return false;
  }
  CUDA_CHECK_R(cudaEventRecord(ev[3], ctx.stream), false);
  CUDA_CHECK_R(cudaMemcpyAsync(h_saxpy.data(), ctx.d_out, bytes,
                               cudaMemcpyDeviceToHost, ctx.stream),
               false);
  if (!LaunchStage("relu", opt, n, ctx)) {
    return false;
  }
  CUDA_CHECK_R(cudaEventRecord(ev[4], ctx.stream), false);
  CUDA_CHECK_R(cudaMemcpyAsync(h_relu.data(), ctx.d_out, bytes,
                               cudaMemcpyDeviceToHost, ctx.stream),
               false);
  CUDA_CHECK_R(cudaEventRecord(ev[5], ctx.stream), false);
  CUDA_CHECK_R(cudaEventSynchronize(ev[5]), false);
  return true;
}

// Прогон конвейера: 1 прогрев + repeat замеров. Медианы шести интервалов
// (мс, включая полный цикл ev0->ev5) — в meds[0..5].
bool TimePipeline(const Options& opt, int n, const std::vector<float>& h_a,
                  const std::vector<float>& h_b, std::vector<float>& h_add,
                  std::vector<float>& h_saxpy, std::vector<float>& h_relu,
                  GpuContext& ctx, std::vector<float>& meds) {
  cudaEvent_t ev[6];
  for (cudaEvent_t& e : ev) {
    CUDA_CHECK_R(cudaEventCreate(&e), false);
  }
  std::vector<float> t[6];
  for (int r = 0; r <= opt.repeat; ++r) {
    if (!RunIteration(opt, n, h_a, h_b, h_add, h_saxpy, h_relu, ctx, ev)) {
      return false;
    }
    if (r == 0) {
      continue;  // Прогрев: замеры не учитываем.
    }
    AppendInterval(ev[0], ev[1], t[0]);
    AppendInterval(ev[1], ev[2], t[1]);
    AppendInterval(ev[2], ev[3], t[2]);
    AppendInterval(ev[3], ev[4], t[3]);
    AppendInterval(ev[4], ev[5], t[4]);
    AppendInterval(ev[0], ev[5], t[5]);
  }
  for (cudaEvent_t& e : ev) {
    CUDA_CHECK_R(cudaEventDestroy(e), false);
  }
  meds.clear();
  for (int k = 0; k < 6; ++k) {
    meds.push_back(MedianOf(t[k]));
  }
  return true;
}

// CPU-сверка (эталон: a+b, alpha*a+b, max(a,0)). Допуск atol + rtol*|ref|:
// на GPU saxpy идёт через FMA, расхождение пропорционально величине.
// max_err[3] — максимальные абсолютные отклонения по add/saxpy/relu.
bool VerifyResults(const Options& opt, int n, const std::vector<float>& h_a,
                   const std::vector<float>& h_b,
                   const std::vector<float>& h_add,
                   const std::vector<float>& h_saxpy,
                   const std::vector<float>& h_relu, double max_err[3]) {
  const double tol = 1e-5, rtol = 1e-5;
  bool ok = true;
  for (int i = 0; i < n; ++i) {
    const double ref[3] = {static_cast<double>(h_a[i]) + h_b[i],
                           static_cast<double>(opt.alpha) * h_a[i] + h_b[i],
                           std::max(static_cast<double>(h_a[i]), 0.0)};
    const float* got[3] = {h_add.data(), h_saxpy.data(), h_relu.data()};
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

// Секции результата в выходном файле: заголовок + add, saxpy, relu.
void WriteResults(std::ofstream& out, const Options& opt, int n,
                  const std::vector<float>& h_add,
                  const std::vector<float>& h_saxpy,
                  const std::vector<float>& h_relu) {
  out << "# lab1 mode=" << opt.mode << " n=" << n << " alpha=" << opt.alpha
      << "\n";
  WriteSection(out, "add", h_add);
  WriteSection(out, "saxpy", h_saxpy);
  WriteSection(out, "relu", h_relu);
}

// Сводный отчёт в stdout: медианы интервалов, максимумы ошибок, вердикт.
void Report(const Options& opt, int grid, int n, const std::vector<float>& meds,
            const double max_err[3], bool ok) {
  std::cout << std::fixed << std::setprecision(4) << "mode=" << opt.mode
            << " n=" << n << " alpha=" << opt.alpha << " block=" << opt.block
            << " grid=" << grid << "\n"
            << "медианы, мс: H2D=" << meds[0] << " add(ядро)=" << meds[1]
            << " saxpy(ядро+коп)=" << meds[2] << " relu(ядро+коп)=" << meds[3]
            << " D2H(коп relu)=" << meds[4] << " полный цикл=" << meds[5]
            << "\n"
            << std::scientific << "max|ошибка| add=" << max_err[0]
            << " saxpy=" << max_err[1] << " relu=" << max_err[2]
            << " (atol 1e-05 + rtol 1e-05*|ref|) — "
            << (ok ? "OK" : "РАСХОЖДЕНИЕ") << "\n"
            << "выделение памяти (3 буфера по "
            << static_cast<size_t>(n) * sizeof(float)
            << " Б) в полный цикл не входит\n";
}

}  // namespace

int main(int argc, char** argv) {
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

  std::vector<float> h_a, h_b;
  if (!ReadInput(opt.in_path, h_a, h_b)) {
    return 2;
  }
  const int n = static_cast<int>(h_a.size());

  std::ofstream out(opt.out_path);
  if (!out) {
    std::cerr << "Не удалось открыть выходной файл: " << opt.out_path << "\n";
    return 1;
  }
  std::vector<float> h_add(n), h_saxpy(n), h_relu(n);
  if (n == 0) {  // Пустой вход: ядра не запускаем.
    WriteResults(out, opt, n, h_add, h_saxpy, h_relu);
    std::cout << "n=0: ядра не запускались.\n";
    return 0;
  }

  GpuContext ctx;
  if (!SetupGpu(static_cast<size_t>(n) * sizeof(float), ctx)) {
    return 1;
  }
  std::vector<float> meds;
  const bool ran =
      TimePipeline(opt, n, h_a, h_b, h_add, h_saxpy, h_relu, ctx, meds);
  const int grid = (n + opt.block - 1) / opt.block;
  DestroyGpu(ctx);
  if (!ran) {
    return 1;
  }

  double max_err[3] = {0.0, 0.0, 0.0};
  const bool ok =
      VerifyResults(opt, n, h_a, h_b, h_add, h_saxpy, h_relu, max_err);
  WriteResults(out, opt, n, h_add, h_saxpy, h_relu);
  Report(opt, grid, n, meds, max_err, ok);
  return ok ? 0 : 1;
}
