/**
 * Dot Product - read() approach (alternative to mmap)
 * 
 * Sometimes simple read() can be faster than mmap for:
 * - Files that fit in cache
 * - Sequential access patterns  
 * - Avoiding page fault overhead
 */

#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <fcntl.h>
#include <unistd.h>
#include <studentlib.h>

namespace solution {

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    // Allocate aligned buffers
    double* __restrict__ A = (double*)aligned_alloc(64, n * sizeof(double));
    double* __restrict__ B = (double*)aligned_alloc(64, n * sizeof(double));

    // Direct read - potentially faster than mmap for small files
    int fd_a = open(a_path.c_str(), O_RDONLY);
    int fd_b = open(b_path.c_str(), O_RDONLY);

    read(fd_a, A, n * sizeof(double));
    read(fd_b, B, n * sizeof(double));

    close(fd_a);
    close(fd_b);

    // Computation kernel
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    __m256d s4 = _mm256_setzero_pd();
    __m256d s5 = _mm256_setzero_pd();
    __m256d s6 = _mm256_setzero_pd();
    __m256d s7 = _mm256_setzero_pd();

    size_t i = 0;
    const size_t N = n;

    // Main loop with aligned loads
    for (; i + 64 <= N; i += 64) {
        s0 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+0]), _mm256_load_pd(&B[i+0]), s0);
        s1 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+4]), _mm256_load_pd(&B[i+4]), s1);
        s2 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+8]), _mm256_load_pd(&B[i+8]), s2);
        s3 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+12]), _mm256_load_pd(&B[i+12]), s3);
        s4 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+16]), _mm256_load_pd(&B[i+16]), s4);
        s5 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+20]), _mm256_load_pd(&B[i+20]), s5);
        s6 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+24]), _mm256_load_pd(&B[i+24]), s6);
        s7 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+28]), _mm256_load_pd(&B[i+28]), s7);

        s0 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+32]), _mm256_load_pd(&B[i+32]), s0);
        s1 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+36]), _mm256_load_pd(&B[i+36]), s1);
        s2 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+40]), _mm256_load_pd(&B[i+40]), s2);
        s3 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+44]), _mm256_load_pd(&B[i+44]), s3);
        s4 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+48]), _mm256_load_pd(&B[i+48]), s4);
        s5 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+52]), _mm256_load_pd(&B[i+52]), s5);
        s6 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+56]), _mm256_load_pd(&B[i+56]), s6);
        s7 = _mm256_fmadd_pd(_mm256_load_pd(&A[i+60]), _mm256_load_pd(&B[i+60]), s7);
    }

    for (; i + 4 <= N; i += 4) {
        s0 = _mm256_fmadd_pd(_mm256_load_pd(&A[i]), _mm256_load_pd(&B[i]), s0);
    }

    // Reduce
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    s4 = _mm256_add_pd(s4, s5);
    s6 = _mm256_add_pd(s6, s7);
    s0 = _mm256_add_pd(s0, s2);
    s4 = _mm256_add_pd(s4, s6);
    s0 = _mm256_add_pd(s0, s4);

    __m128d lo = _mm256_castpd256_pd128(s0);
    __m128d hi = _mm256_extractf128_pd(s0, 1);
    lo = _mm_add_pd(lo, hi);
    double result = _mm_cvtsd_f64(_mm_add_pd(lo, _mm_unpackhi_pd(lo, lo)));

    for (; i < N; ++i) result += A[i] * B[i];

    free(A);
    free(B);

    // Write output
    std::string out = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    int fd = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write(fd, &result, 8);
    close(fd);

    return out;
}

} // namespace solution
