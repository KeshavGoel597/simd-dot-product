#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <omp.h>
#include <studentlib.h>

namespace solution {

inline float hsum_ps(__m512 v) {
    v = _mm512_hadd_ps(v, v);
    v = _mm512_hadd_ps(v, v);
    __m128 sum128 = _mm512_castps512_ps128(v);
    sum128 = _mm_hadd_ps(sum128, sum128);
    return _mm_cvtss_f32(_mm_hadd_ps(sum128, sum128));
}

std::string compute(const std::string& a_path, const std::string& b_path, int n) {
    size_t N = static_cast<size_t>(n);
    float* A = static_cast<float*>(_mm_malloc(N * sizeof(float), 64));
    float* B = static_cast<float*>(_mm_malloc(N * sizeof(float), 64));

    std::ifstream file_a(a_path, std::ios::binary);
    file_a.read(reinterpret_cast<char*>(A), N * sizeof(float));
    file_a.close();

    std::ifstream file_b(b_path, std::ios::binary);
    file_b.read(reinterpret_cast<char*>(B), N * sizeof(float));
    file_b.close();

    const int num_threads = 12;
    std::vector<float> partial_sums(num_threads, 0.0f);

#pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        float thread_sum = 0.0f;
        size_t chunk_size = N / num_threads;
        size_t start = static_cast<size_t>(tid) * chunk_size;
        size_t end = (tid < num_threads - 1) ? start + chunk_size : N;

        const size_t VL = 16;
        size_t nn = start + ((end - start) / VL) * VL;

        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps();
        __m512 s3 = _mm512_setzero_ps();

        for (size_t i = start; i < nn; i += 64) {
            __m512 a0 = _mm512_load_ps(A + i +  0); __m512 b0 = _mm512_load_ps(B + i +  0);
            __m512 a1 = _mm512_load_ps(A + i + 16); __m512 b1 = _mm512_load_ps(B + i + 16);
            __m512 a2 = _mm512_load_ps(A + i + 32); __m512 b2 = _mm512_load_ps(B + i + 32);
            __m512 a3 = _mm512_load_ps(A + i + 48); __m512 b3 = _mm512_load_ps(B + i + 48);

            s0 = _mm512_fmadd_ps(a0, b0, s0);
            s1 = _mm512_fmadd_ps(a1, b1, s1);
            s2 = _mm512_fmadd_ps(a2, b2, s2);
            s3 = _mm512_fmadd_ps(a3, b3, s3);
        }

        __m512 total = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        thread_sum += hsum_ps(total);

        for (size_t i = nn; i < end; ++i) {
            thread_sum += A[i] * B[i];
        }

        partial_sums[tid] = thread_sum;
    }

    float result = 0.0f;
    for (int t = 0; t < num_threads; ++t) {
        result += partial_sums[t];
    }

    _mm_free(A);
    _mm_free(B);

    std::string outpath = (std::filesystem::temp_directory_path() / "dotout.dat").string();
    std::ofstream out(outpath, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&result), sizeof(float));
    out.close();

    return outpath;
}

}  // namespace solution
