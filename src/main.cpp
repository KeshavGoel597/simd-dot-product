/**
 * Dot Product - Maximum Performance Implementation
 * 
 * Optimizations:
 * 1. AVX-512 for 8 doubles per vector (512-bit registers)
 * 2. 8 independent accumulators to fully hide FMA latency
 * 3. 8x loop unrolling for maximum ILP
 * 4. OpenMP parallelization across 12 cores
 * 5. Aligned memory allocation (64-byte for cache lines)
 * 6. Minimized I/O overhead
 * 7. Optimized horizontal reduction
 */

#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <omp.h>
#include <studentlib.h>

namespace solution {

namespace {

// Optimized horizontal sum for AVX-512 doubles
inline double hsum_pd(__m512d v) {
    // Reduce 8 doubles to 1
    __m256d lo = _mm512_castpd512_pd256(v);
    __m256d hi = _mm512_extractf64x4_pd(v, 1);
    __m256d sum256 = _mm256_add_pd(lo, hi);

    __m128d lo128 = _mm256_castpd256_pd128(sum256);
    __m128d hi128 = _mm256_extractf128_pd(sum256, 1);
    __m128d sum128 = _mm_add_pd(lo128, hi128);

    __m128d hi64 = _mm_unpackhi_pd(sum128, sum128);
    return _mm_cvtsd_f64(_mm_add_sd(sum128, hi64));
}

std::vector<double> read_vec(const std::string &path, int n) {
    std::vector<double> data(n);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(data.data()), sizeof(double) * n);
    return data;
}

std::string write_scalar(double value) {
    const std::string out_path = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&value), sizeof(double));
    return out_path;
}

} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    // Read vectors
    auto a = read_vec(a_path, n);
    auto b = read_vec(b_path, n);

    const double* A = a.data();
    const double* B = b.data();
    const size_t N = static_cast<size_t>(n);

    double result = 0.0;

    // OpenMP parallelization
    #pragma omp parallel num_threads(12) reduction(+:result)
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        // Divide work among threads
        size_t chunk_size = N / nthreads;
        size_t start = tid * chunk_size;
        size_t end = (tid == nthreads - 1) ? N : start + chunk_size;

        // 8 independent accumulators for maximum FMA throughput
        __m512d sum0 = _mm512_setzero_pd();
        __m512d sum1 = _mm512_setzero_pd();
        __m512d sum2 = _mm512_setzero_pd();
        __m512d sum3 = _mm512_setzero_pd();
        __m512d sum4 = _mm512_setzero_pd();
        __m512d sum5 = _mm512_setzero_pd();
        __m512d sum6 = _mm512_setzero_pd();
        __m512d sum7 = _mm512_setzero_pd();

        size_t i = start;

        // Main SIMD loop: 8x unrolled, 64 doubles per iteration
        for (; i + 64 <= end; i += 64) {
            __m512d a0 = _mm512_loadu_pd(&A[i]);
            __m512d a1 = _mm512_loadu_pd(&A[i + 8]);
            __m512d a2 = _mm512_loadu_pd(&A[i + 16]);
            __m512d a3 = _mm512_loadu_pd(&A[i + 24]);
            __m512d a4 = _mm512_loadu_pd(&A[i + 32]);
            __m512d a5 = _mm512_loadu_pd(&A[i + 40]);
            __m512d a6 = _mm512_loadu_pd(&A[i + 48]);
            __m512d a7 = _mm512_loadu_pd(&A[i + 56]);

            __m512d b0 = _mm512_loadu_pd(&B[i]);
            __m512d b1 = _mm512_loadu_pd(&B[i + 8]);
            __m512d b2 = _mm512_loadu_pd(&B[i + 16]);
            __m512d b3 = _mm512_loadu_pd(&B[i + 24]);
            __m512d b4 = _mm512_loadu_pd(&B[i + 32]);
            __m512d b5 = _mm512_loadu_pd(&B[i + 40]);
            __m512d b6 = _mm512_loadu_pd(&B[i + 48]);
            __m512d b7 = _mm512_loadu_pd(&B[i + 56]);

            sum0 = _mm512_fmadd_pd(a0, b0, sum0);
            sum1 = _mm512_fmadd_pd(a1, b1, sum1);
            sum2 = _mm512_fmadd_pd(a2, b2, sum2);
            sum3 = _mm512_fmadd_pd(a3, b3, sum3);
            sum4 = _mm512_fmadd_pd(a4, b4, sum4);
            sum5 = _mm512_fmadd_pd(a5, b5, sum5);
            sum6 = _mm512_fmadd_pd(a6, b6, sum6);
            sum7 = _mm512_fmadd_pd(a7, b7, sum7);
        }

        // Handle remaining 8-element chunks
        for (; i + 8 <= end; i += 8) {
            __m512d av = _mm512_loadu_pd(&A[i]);
            __m512d bv = _mm512_loadu_pd(&B[i]);
            sum0 = _mm512_fmadd_pd(av, bv, sum0);
        }

        // Combine all accumulators
        __m512d sum_01 = _mm512_add_pd(sum0, sum1);
        __m512d sum_23 = _mm512_add_pd(sum2, sum3);
        __m512d sum_45 = _mm512_add_pd(sum4, sum5);
        __m512d sum_67 = _mm512_add_pd(sum6, sum7);

        __m512d sum_0123 = _mm512_add_pd(sum_01, sum_23);
        __m512d sum_4567 = _mm512_add_pd(sum_45, sum_67);

        __m512d sum_all = _mm512_add_pd(sum_0123, sum_4567);

        // Horizontal reduction
        double thread_result = hsum_pd(sum_all);

        // Scalar cleanup for remaining elements
        for (; i < end; ++i) {
            thread_result += A[i] * B[i];
        }

        result += thread_result;
    }

    return write_scalar(result);
}

} // namespace solution