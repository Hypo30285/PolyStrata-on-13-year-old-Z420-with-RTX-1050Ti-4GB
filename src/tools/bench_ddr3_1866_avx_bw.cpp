// Native C++17 Quad-Channel DDR3-1866 AVX-1.0 Sustained Bandwidth Benchmark
// Hardware: HP Z420 Workstation | Xeon E5-2697 v2 (12C/24T Ivy Bridge-EP)
//           128 GB (8x 16GB Samsung M393B2G70DB0-CMA DDR3-1866 PC3-14900R 2Rx4 ECC RDIMM)
// Compile: g++ -O3 -std=c++17 -march=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma -pthread src/tools/bench_ddr3_1866_avx_bw.cpp -o bin/bench_ddr3_1866_avx_bw

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static void pin_physical_first(int tid) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    int core = (tid < 12) ? tid : tid;
    CPU_SET(core % 24, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

struct BenchResult {
    double read_gbps;
    double copy_gbps;
    double triad_gbps;
};

static BenchResult run_stream_avx(int n_threads, size_t total_bytes, int iters) {
    size_t per_thread = (total_bytes / n_threads) & ~((size_t)63);
    size_t actual_bytes = per_thread * n_threads;

    float* A = static_cast<float*>(aligned_alloc(64, actual_bytes));
    float* B = static_cast<float*>(aligned_alloc(64, actual_bytes));
    float* C = static_cast<float*>(aligned_alloc(64, actual_bytes));

    // Parallel first-touch initialization across memory channels
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                pin_physical_first(t);
                float* a = A + (t * per_thread) / sizeof(float);
                float* b = B + (t * per_thread) / sizeof(float);
                float* c = C + (t * per_thread) / sizeof(float);
                size_t n = per_thread / sizeof(float);
                for (size_t i = 0; i < n; ++i) {
                    a[i] = 1.0f;
                    b[i] = 2.0f;
                    c[i] = 0.0f;
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    volatile float sink = 0.0f;

    // 1. AVX 256-bit Stream Read (models MoE cold expert weight streaming)
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                pin_physical_first(t);
                const float* a = A + (t * per_thread) / sizeof(float);
                size_t n = per_thread / sizeof(float);
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                for (size_t i = 0; i < n; i += 32) {
                    acc0 = _mm256_add_ps(acc0, _mm256_load_ps(a + i));
                    acc1 = _mm256_add_ps(acc1, _mm256_load_ps(a + i + 8));
                    acc2 = _mm256_add_ps(acc2, _mm256_load_ps(a + i + 16));
                    acc3 = _mm256_add_ps(acc3, _mm256_load_ps(a + i + 24));
                }
                acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, acc0);
                if (tmp[0] == 123456.7f) sink = tmp[0];
            });
        }
        for (auto& th : pool) th.join();
    }
    double dt_read = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double read_gbps = (static_cast<double>(actual_bytes) * iters) / (dt_read * 1e9);

    // 2. AVX 256-bit Stream Copy (C[i] = A[i] with non-temporal store _mm256_stream_ps)
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                pin_physical_first(t);
                const float* a = A + (t * per_thread) / sizeof(float);
                float* c = C + (t * per_thread) / sizeof(float);
                size_t n = per_thread / sizeof(float);
                for (size_t i = 0; i < n; i += 32) {
                    _mm256_stream_ps(c + i, _mm256_load_ps(a + i));
                    _mm256_stream_ps(c + i + 8, _mm256_load_ps(a + i + 8));
                    _mm256_stream_ps(c + i + 16, _mm256_load_ps(a + i + 16));
                    _mm256_stream_ps(c + i + 24, _mm256_load_ps(a + i + 24));
                }
                _mm_sfence();
            });
        }
        for (auto& th : pool) th.join();
    }
    double dt_copy = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double copy_gbps = (2.0 * static_cast<double>(actual_bytes) * iters) / (dt_copy * 1e9);

    // 3. AVX 256-bit Stream Triad (C[i] = A[i] + s * B[i] with non-temporal store)
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                pin_physical_first(t);
                const float* a = A + (t * per_thread) / sizeof(float);
                const float* b = B + (t * per_thread) / sizeof(float);
                float* c = C + (t * per_thread) / sizeof(float);
                size_t n = per_thread / sizeof(float);
                __m256 scalar = _mm256_set1_ps(3.0f);
                for (size_t i = 0; i < n; i += 16) {
                    __m256 v0 = _mm256_add_ps(_mm256_load_ps(a + i), _mm256_mul_ps(scalar, _mm256_load_ps(b + i)));
                    __m256 v1 = _mm256_add_ps(_mm256_load_ps(a + i + 8), _mm256_mul_ps(scalar, _mm256_load_ps(b + i + 8)));
                    _mm256_stream_ps(c + i, v0);
                    _mm256_stream_ps(c + i + 8, v1);
                }
                _mm_sfence();
            });
        }
        for (auto& th : pool) th.join();
    }
    double dt_triad = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double triad_gbps = (3.0 * static_cast<double>(actual_bytes) * iters) / (dt_triad * 1e9);

    free(A);
    free(B);
    free(C);
    (void)sink;
    return {read_gbps, copy_gbps, triad_gbps};
}

int main() {
    const size_t buf_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL; // 2 GiB per array (6 GiB total working set >> 30 MiB L3)
    const int iters = 6;
    printf("================================================================================\n");
    printf("  HP Z420 128GB Samsung DDR3-1866 (PC3-14900R, 2Rx4) AVX-1.0 STREAM Benchmark\n");
    printf("  Theoretical Quad-Channel Peak: 59.73 GB/s (4 x 64-bit @ 1866 MT/s)\n");
    printf("  Previous 1333 MT/s Theoretical Peak: 42.66 GB/s (+40.0%% Hardware Lift)\n");
    printf("================================================================================\n");
    for (int th : {6, 12, 24}) {
        BenchResult r = run_stream_avx(th, buf_bytes, iters);
        printf("  Threads = %2d (%s) | AVX Read: %6.2f GB/s (%5.1f%% of 59.7 GB/s) | Copy: %6.2f GB/s | Triad: %6.2f GB/s\n",
               th,
               th == 12 ? "12 Physical Cores, 0 SMT" : (th == 6 ? " 6 Physical Cores, 0 SMT" : "24 Logical SMT Threads  "),
               r.read_gbps, (r.read_gbps / 59.73) * 100.0, r.copy_gbps, r.triad_gbps);
    }
    printf("================================================================================\n");
    return 0;
}
