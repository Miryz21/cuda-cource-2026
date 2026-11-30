// Lab 2: CLI-обвес над GEMM-ядрами из src/kernels.cu.
//
// Читает «M K N», затем A (M×K) и B (K×N) по строкам, считает C = A*B ядром
// naive или tiled (shared memory), сверяет с cuBLAS (эталон FP32, сравнение по
// формуле допуска gamma(2K)*S_ij из задания), меряет CUDA events H2D / ядро /
// D2H / полный цикл (CPU-таймер), пишет в --output «M N» и M×N значений C.
// Отдельный режим bank — эксперимент по bank conflicts (замер времени, stdout).
// Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные аргументы.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "kernels.h"

// Проверка CUDA-вызова с выходом из функции заданным значением (в main — 1, в bool — false).
#define CUDA_CHECK(call) CUDA_CHECK_R((call), 1)
#define CUDA_CHECK_R(call, retval)                                                                 \
    do {                                                                                           \
        cudaError_t err_ = (call);                                                                 \
        if (err_ != cudaSuccess) {                                                                 \
            std::cerr << "CUDA ошибка: " << cudaGetErrorString(err_) << " (строка " << __LINE__    \
                      << ")\n";                                                                    \
            return retval;                                                                         \
        }                                                                                          \
    } while (0)

namespace {

void PrintHelp() {
    std::cout << "Lab 2: матричное умножение C = A*B на GPU (naive / tiled / cuBLAS).\n"
                 "Использование: ./submission --input <путь> --output <путь> "
                 "[--mode naive|tiled|bank] [--tile 16|32] [--repeat n]\n"
                 "Вход: «M K N», далее M строк A по K чисел, затем K строк B по N чисел (float, "
                 "row-major). Выход: «M N», затем M строк C по N чисел (9 значащих цифр).\n"
                 "Режимы: naive — чтение из global memory; tiled — тайлы в shared memory "
                 "(tile 16 по умолчанию, 32 — крупнее); bank — эксперимент по bank conflicts "
                 "(результат в stdout, в выходном файле только заголовок «M N»). "
                 "По умолчанию: tiled.\n"
                 "Эталон — cuBLAS SGEMM (FP32, default math). Допуск элемента: gamma(2K)*S_ij, "
                 "gamma(q)=q*u/(1-q*u), u=2^-24, S_ij=sum_k |A_ik*B_kj|.\n"
                 "--repeat — число замеров ядра после прогрева (по умолчанию 10).\n"
                 "Пустые M/K/N допустимы: при M=0 или N=0 C не содержит значений, ядро не "
                 "запускается; при K=0 C равна нулям.\n"
                 "Коды возврата: 0 — успех, 1 — ошибка выполнения, 2 — неверные аргументы.\n";
}

bool ReadInput(const std::string &path, int &m, int &k, int &n, std::vector<float> &a,
               std::vector<float> &b) {
    std::ifstream in(path);
    long lm = 0, lk = 0, ln = 0;
    if (!(in >> lm >> lk >> ln) || lm < 0 || lk < 0 || ln < 0 || lm > INT32_MAX || lk > INT32_MAX ||
        ln > INT32_MAX) {
        std::cerr << "Некорректный входной файл: " << path
                  << " (первая строка: «M K N», положительные размеры)\n";
        return false;
    }
    m = static_cast<int>(lm);
    k = static_cast<int>(lk);
    n = static_cast<int>(ln);
    a.resize(static_cast<size_t>(m) * k);
    b.resize(static_cast<size_t>(k) * n);
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(in >> a[i])) {
            std::cerr << path << ": ожидалось M*K=" << a.size() << " чисел A, обрыв на " << i
                      << "\n";
            return false;
        }
    }
    for (size_t i = 0; i < b.size(); ++i) {
        if (!(in >> b[i])) {
            std::cerr << path << ": ожидалось K*N=" << b.size() << " чисел B, обрыв на " << i
                      << "\n";
            return false;
        }
    }
    return true;
}

float MedianOf(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    size_t mid = v.size() / 2;
    return v.empty() ? 0.0f : (v.size() % 2 ? v[mid] : (v[mid - 1] + v[mid]) * 0.5f);
}

// Элементный допуск из задания: gamma(2K)*S_ij (FP64-эталон по FP32-входам).
bool CheckTolerances(int m, int k, int n, const std::vector<float> &a, const std::vector<float> &b,
                     const std::vector<float> &got, double &max_ratio, double &max_abs) {
    const double u = 1.0 / (1 << 24); // 2^-24
    const double q = 2.0 * k;
    const double gamma = (q * u) / (1.0 - q * u);
    max_ratio = 0.0;
    max_abs = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            double ref64 = 0.0;
            for (int p = 0; p < k; ++p) {
                const double av = static_cast<double>(a[static_cast<size_t>(i) * k + p]);
                const double bv = static_cast<double>(b[static_cast<size_t>(p) * n + j]);
                s += std::fabs(av * bv);
                ref64 += av * bv;
            }
            const double diff =
                std::fabs(static_cast<double>(got[static_cast<size_t>(i) * n + j]) - ref64);
            const double threshold = gamma * s;
            max_abs = std::max(max_abs, diff);
            max_ratio = std::max(max_ratio, diff / (threshold > 0.0 ? threshold : 1e-300));
            if (diff > threshold) {
                return false;
            }
        }
    }
    return true;
}

// Разобранные параметры командной строки.
struct Options {
    std::string in_path, out_path, mode = "tiled";
    int tile = 16;
    int repeat = 10;
};

// --tile/--repeat: строка должна быть числом; записать в slot, rc=0, иначе rc=2.
int ApplyNumericOption(const std::string &flag, const std::string &v, int &slot) {
    char *end = nullptr;
    std::strtod(v.c_str(), &end);
    if (end == v.c_str() || *end != '\0') {
        std::cerr << flag << ": требуется число\n";
        return 2;
    }
    slot = std::atoi(v.c_str());
    return 0;
}

// Флаг, требующий значения: --input/--output/--mode/--tile/--repeat.
int ReadFlagValue(int &i, int argc, char **argv, const std::string &flag, Options &opt) {
    if (i + 1 >= argc) {
        std::cerr << flag << ": требуется значение\n";
        std::exit(2);
    }
    const std::string v = argv[++i];
    if (flag == "--input") {
        opt.in_path = v;
    } else if (flag == "--output") {
        opt.out_path = v;
    } else if (flag == "--mode") {
        opt.mode = v;
    } else if (flag == "--tile") {
        return ApplyNumericOption(flag, v, opt.tile);
    } else if (flag == "--repeat") {
        return ApplyNumericOption(flag, v, opt.repeat);
    }
    return 0;
}

// Проверка разобранных значений; rc=2 при нарушении.
int ValidateOptions(const Options &opt) {
    if (opt.mode != "naive" && opt.mode != "tiled" && opt.mode != "bank") {
        std::cerr << "--mode: ожидается naive|tiled|bank\n";
        return 2;
    }
    if (opt.tile != 16 && opt.tile != 32) {
        std::cerr << "--tile: ожидается 16 или 32\n";
        return 2;
    }
    if (opt.repeat < 1) {
        std::cerr << "--repeat: >= 1\n";
        return 2;
    }
    if (opt.in_path.empty() || opt.out_path.empty()) {
        std::cerr << "Требуется --input <путь> --output <путь> (см. --help)\n";
        return 2;
    }
    return 0;
}

// Разбор аргументов; rc=0/2; help=true при --help/-h (rc=0).
int ParseArgs(int argc, char **argv, Options &opt, bool &help) {
    help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--input" || flag == "--output" || flag == "--mode" || flag == "--tile" ||
            flag == "--repeat") {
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

// Эксперимент по bank conflicts: 32 потока читают столбец shared-массива [64][32]
// (32-кратный конфликт) против [64][33] (padding). Медианы — в stdout.
int RunBankExperiment(const Options &opt) {
    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 32 * sizeof(float)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int rows = 64, reps = 32768;
    std::vector<float> times[2];
    for (int warm = 0; warm <= opt.repeat; ++warm) {
        for (int variant = 0; variant < 2; ++variant) {
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            if (!LaunchBankDemo(variant, rows, reps, d_out, stream)) {
                std::cerr << "Ошибка запуска bank-ядра\n";
                return 1;
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            if (warm > 0) {
                times[variant].push_back(ms);
            }
        }
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_out));
    std::cout << "bank-эксперимент: 1 блок, 32 потока, чтение столбца shared-массива, rows=" << rows
              << " reps=" << reps << "\n"
              << std::fixed << std::setprecision(4)
              << "медиана [64][32] (конфликт 32x): " << MedianOf(times[0]) << " мс\n"
              << "медиана [64][33] (padding):     " << MedianOf(times[1]) << " мс\n";
    return 0;
}

// Ресурсы для GEMM на GPU: матрицы, поток, cuBLAS-хэндл.
struct GpuContext {
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_ref = nullptr;
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
};

bool SetupGemm(size_t bytes_a, size_t bytes_b, size_t bytes_c, GpuContext &ctx) {
    CUDA_CHECK_R(cudaMalloc(&ctx.d_a, bytes_a), false);
    CUDA_CHECK_R(cudaMalloc(&ctx.d_b, bytes_b), false);
    CUDA_CHECK_R(cudaMalloc(&ctx.d_c, bytes_c), false);
    CUDA_CHECK_R(cudaMalloc(&ctx.d_ref, bytes_c), false);
    if (cublasCreate(&ctx.handle) != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "Не удалось создать cuBLAS-хэндл\n";
        return false;
    }
    CUDA_CHECK_R(cudaStreamCreate(&ctx.stream), false);
    if (cublasSetStream(ctx.handle, ctx.stream) != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "Не удалось привязать cuBLAS к потоку\n";
        return false;
    }
    return true;
}

void DestroyGemm(GpuContext &ctx) {
    cudaStreamDestroy(ctx.stream);
    cublasDestroy(ctx.handle);
    cudaFree(ctx.d_a);
    cudaFree(ctx.d_b);
    cudaFree(ctx.d_c);
    cudaFree(ctx.d_ref);
}

// row-major C(M,N) = A(M,K)*B(K,N) как column-major: C' = B' * A'.
bool CublasGemm(GpuContext &ctx, GemmDims dims) {
    const float one = 1.0f, zero = 0.0f;
    return cublasSgemm(ctx.handle, CUBLAS_OP_N, CUBLAS_OP_N, dims.n, dims.m, dims.k, &one, ctx.d_b,
                       dims.n, ctx.d_a, dims.k, &zero, ctx.d_ref, dims.n) == CUBLAS_STATUS_SUCCESS;
}

// Замер ядра cuBLAS: прогрев + repeat, CUDA events вокруг запуска.
bool RunCublasBench(int repeat, GemmDims dims, GpuContext &ctx, std::vector<float> &times) {
    cudaEvent_t ev0, ev1;
    CUDA_CHECK_R(cudaEventCreate(&ev0), false);
    CUDA_CHECK_R(cudaEventCreate(&ev1), false);
    for (int r = 0; r <= repeat; ++r) {
        CUDA_CHECK_R(cudaEventRecord(ev0, ctx.stream), false);
        if (!CublasGemm(ctx, dims)) {
            std::cerr << "Ошибка cuBLAS SGEMM\n";
            return false;
        }
        CUDA_CHECK_R(cudaEventRecord(ev1, ctx.stream), false);
        CUDA_CHECK_R(cudaEventSynchronize(ev1), false);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (r > 0) {
            times.push_back(ms);
        }
    }
    CUDA_CHECK_R(cudaEventDestroy(ev0), false);
    CUDA_CHECK_R(cudaEventDestroy(ev1), false);
    return true;
}

// Замер конвейера H2D + ядро + D2H: прогрев и repeat замеров, CUDA events вокруг фаз,
// полный цикл — CPU-таймер. Медианы по фазам пишутся в meds[0..3].
bool TimePipeline(int repeat, const char *mode, int tile, GemmDims dims,
                  const std::vector<float> &h_a, const std::vector<float> &h_b,
                  std::vector<float> &h_c, size_t bytes_a, size_t bytes_b, size_t bytes_c,
                  GpuContext &ctx, std::vector<float> &meds) {
    cudaEvent_t ev[4];
    for (cudaEvent_t &e : ev) {
        CUDA_CHECK_R(cudaEventCreate(&e), false);
    }
    std::vector<float> t_h2d, t_kernel, t_d2h, t_total;
    for (int r = 0; r <= repeat; ++r) {
        auto cpu_start = std::chrono::steady_clock::now();
        CUDA_CHECK_R(cudaEventRecord(ev[0], ctx.stream), false);
        CUDA_CHECK_R(
            cudaMemcpyAsync(ctx.d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice, ctx.stream),
            false);
        CUDA_CHECK_R(
            cudaMemcpyAsync(ctx.d_b, h_b.data(), bytes_b, cudaMemcpyHostToDevice, ctx.stream),
            false);
        CUDA_CHECK_R(cudaEventRecord(ev[1], ctx.stream), false);
        if (!LaunchGemm(mode, tile, dims, ctx.d_a, ctx.d_b, ctx.d_c, ctx.stream)) {
            std::cerr << "Ошибка запуска ядра " << mode << "\n";
            return false;
        }
        CUDA_CHECK_R(cudaEventRecord(ev[2], ctx.stream), false);
        CUDA_CHECK_R(
            cudaMemcpyAsync(h_c.data(), ctx.d_c, bytes_c, cudaMemcpyDeviceToHost, ctx.stream),
            false);
        CUDA_CHECK_R(cudaEventRecord(ev[3], ctx.stream), false);
        CUDA_CHECK_R(cudaEventSynchronize(ev[3]), false);
        auto cpu_stop = std::chrono::steady_clock::now();
        if (r > 0) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[0], ev[1]);
            t_h2d.push_back(ms);
            cudaEventElapsedTime(&ms, ev[1], ev[2]);
            t_kernel.push_back(ms);
            cudaEventElapsedTime(&ms, ev[2], ev[3]);
            t_d2h.push_back(ms);
            t_total.push_back(
                std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count());
        }
    }
    for (cudaEvent_t &e : ev) {
        CUDA_CHECK_R(cudaEventDestroy(e), false);
    }
    meds = {MedianOf(t_h2d), MedianOf(t_kernel), MedianOf(t_d2h), MedianOf(t_total)};
    return true;
}

// Сводка замеров + сверка с допуском gamma(2K)*S_ij по FP64-эталону; rc=1 при расхождении.
int ReportResults(const Options &opt, GemmDims dims, const std::vector<float> &h_a,
                  const std::vector<float> &h_b, const std::vector<float> &h_c,
                  const std::vector<float> &meds, double cublas_med) {
    const double flops = 2.0 * dims.m * dims.n * dims.k;
    auto gflops = [](double f, double ms) { return ms > 0.0 ? f / (ms * 1e6) : 0.0; };
    double max_ratio = 0.0, max_abs = 0.0;
    const bool tol_ok = CheckTolerances(dims.m, dims.k, dims.n, h_a, h_b, h_c, max_ratio, max_abs);
    std::cout << std::fixed << std::setprecision(4) << "mode=" << opt.mode << " tile=" << opt.tile
              << " M=" << dims.m << " K=" << dims.k << " N=" << dims.n << " repeat=" << opt.repeat
              << "\n"
              << "медианы, мс: H2D=" << meds[0] << " ядро(" << opt.mode << ")=" << meds[1]
              << " D2H=" << meds[2] << " полный цикл(CPU)=" << meds[3] << "\n"
              << "GFLOP/s: " << opt.mode << "=" << gflops(flops, meds[1])
              << " cuBLAS=" << gflops(flops, cublas_med) << "\n"
              << "max|ошибка| к FP64- эталону = " << std::scientific << max_abs
              << ", max доля допуска gamma(2K)*S_ij = " << max_ratio << " — "
              << (tol_ok ? "OK" : "РАСХОЖДЕНИЕ") << "\n"
              << "выделение памяти и передачи CPU<->GPU в замер ядра не входят; полный цикл — "
                 "CPU-таймер вокруг H2D+ядро+D2H (без cudaMalloc)\n";
    return tol_ok ? 0 : 1;
}

void WriteResults(std::ostream &out, const std::vector<float> &c, int n);

// Эталон cuBLAS: один прогон SGEMM для корректности (C_ref) + замер ядра; медиана — в out.
bool RunCublasReference(int repeat, GemmDims dims, GpuContext &ctx, double &out_med) {
    if (!CublasGemm(ctx, dims)) {
        std::cerr << "Ошибка cuBLAS SGEMM\n";
        return false;
    }
    CUDA_CHECK_R(cudaStreamSynchronize(ctx.stream), false);
    std::vector<float> times;
    if (!RunCublasBench(repeat, dims, ctx, times)) {
        return false;
    }
    out_med = MedianOf(times);
    return true;
}

// Особые режимы, не требующие GEMM-контекста: bank-эксперимент и нулевые размерности.
// Возвращает rc прогона; -1, если нужен обычный путь (ядро + cuBLAS).
int RunSpecialCase(const Options &opt, std::ostream &out, int m, int k, int n,
                   const std::vector<float> &h_c) {
    if (opt.mode == "bank") {
        return RunBankExperiment(opt);
    }
    if (m == 0 || k == 0 || n == 0) {
        // Нулевая размерность: при M=0 или N=0 значений C нет; при K=0 C равна нулям.
        WriteResults(out, h_c, n);
        std::cout << "M=" << m << " K=" << k << " N=" << n << ": ядро не запускалось.\n";
        return 0;
    }
    return -1;
}

void WriteResults(std::ostream &out, const std::vector<float> &c, int n) {
    for (size_t i = 0; i < c.size(); ++i) {
        out << c[i]
            << (n > 0 && i % static_cast<size_t>(n) == static_cast<size_t>(n) - 1 ? '\n' : ' ');
    }
}

} // namespace

int main(int argc, char **argv) {
    Options opt;
    bool help = false;
    const int parse_rc = ParseArgs(argc, argv, opt, help);
    if (help) {
        PrintHelp();
        return 0;
    }
    if (parse_rc != 0) {
        return parse_rc;
    }

    std::vector<float> h_a, h_b, h_c;
    int m = 0, k = 0, n = 0;
    if (!ReadInput(opt.in_path, m, k, n, h_a, h_b)) {
        return 2;
    }

    std::ofstream out(opt.out_path);
    if (!out) {
        std::cerr << "Не удалось открыть выходной файл: " << opt.out_path << "\n";
        return 1;
    }
    out << m << ' ' << n << '\n' << std::setprecision(9);
    h_c.resize(static_cast<size_t>(m) * n);

    const int special = RunSpecialCase(opt, out, m, k, n, h_c);
    if (special >= 0) {
        return special;
    }

    const GemmDims dims{m, k, n};
    const size_t bytes_a = static_cast<size_t>(m) * k * sizeof(float);
    const size_t bytes_b = static_cast<size_t>(k) * n * sizeof(float);
    const size_t bytes_c = h_c.size() * sizeof(float);
    GpuContext ctx;
    if (!SetupGemm(bytes_a, bytes_b, bytes_c, ctx)) {
        return 1;
    }

    std::vector<float> meds;
    if (!TimePipeline(opt.repeat, opt.mode.c_str(), opt.tile, dims, h_a, h_b, h_c, bytes_a, bytes_b,
                      bytes_c, ctx, meds)) {
        return 1;
    }
    double cublas_med = 0.0;
    if (!RunCublasReference(opt.repeat, dims, ctx, cublas_med)) {
        return 1;
    }
    DestroyGemm(ctx);

    WriteResults(out, h_c, n);
    return ReportResults(opt, dims, h_a, h_b, h_c, meds, cublas_med);
}
