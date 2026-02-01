#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <omp.h>
#include <studentlib.h>

namespace solution {

inline double hsum_pd(__m512d v) {
    v = _mm512_hadd_pd(v, v);
    v = _mm512_hadd_pd(v, v);
    __m128d sum128 = _mm512_castpd512_pd128(v);
    return _mm_cvtsd_f64(_mm_hadd_pd(sum128, sum128));
}

std::string compute(const std::string& a_path, const std::string& b_path, int n) {
    size_t N = static_cast<size_t>(n);
    double* A = static_cast<double*>(_mm_malloc(N * sizeof(double), 64));
    double* B = static_cast<double*>(_mm_malloc(N * sizeof(double), 64));

    std::ifstream file_a(a_path, std::ios::binary);
    file_a.read(reinterpret_cast<char*>(A), N * sizeof(double));
    file_a.close();

    std::ifstream file_b(b_path, std::ios::binary);
    file_b.read(reinterpret_cast<char*>(B), N * sizeof(double));
    file_b.close();

    const int num_threads = 12;
    std::vector<double> partial_sums(num_threads, 0.0);

#pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        double thread_sum = 0.0;
        size_t chunk_size = N / num_threads;
        size_t start = static_cast<size_t>(tid) * chunk_size;
        size_t end = (tid < num_threads - 1) ? start + chunk_size : N;

        const size_t VL = 8;
        size_t nn = start + ((end - start) / VL) * VL;

        __m512d s0 = _mm512_setzero_pd();
        __m512d s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd();
        __m512d s3 = _mm512_setzero_pd();

        for (size_t i = start; i < nn; i += 32) {  // 32 = 4*8 doubles = 256 bytes? Wait, VL*8B=64B, 4x=256B? No.
            // Correction: step 4*VL doubles = 32 doubles = 256 bytes
            __m
