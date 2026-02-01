/**
 * Dot Product - Ultra Aggressive for Rank 1
 */

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <studentlib.h>

namespace solution {

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    int fd_a = open(a_path.c_str(), O_RDONLY);
    int fd_b = open(b_path.c_str(), O_RDONLY);

    const size_t size = n * sizeof(double);

    const double* A = (const double*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd_a, 0);
    const double* B = (const double*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd_b, 0);

    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    __m256d s4 = _mm256_setzero_pd(), s5 = _mm256_setzero_pd();
    __m256d s6 = _mm256_setzero_pd(), s7 = _mm256_setzero_pd();
    __m256d s8 = _mm256_setzero_pd(), s9 = _mm256_setzero_pd();
    __m256d s10 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd();
    __m256d s12 = _mm256_setzero_pd(), s13 = _mm256_setzero_pd();
    __m256d s14 = _mm256_setzero_pd(), s15 = _mm256_setzero_pd();

    size_t i = 0;
    const size_t N = n;

    // 32x unrolling: 128 doubles per iteration
    for (; i + 128 <= N; i += 128) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+0]), _mm256_loadu_pd(&B[i+0]), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+4]), _mm256_loadu_pd(&B[i+4]), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+8]), _mm256_loadu_pd(&B[i+8]), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+12]), _mm256_loadu_pd(&B[i+12]), s3);
        s4 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+16]), _mm256_loadu_pd(&B[i+16]), s4);
        s5 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+20]), _mm256_loadu_pd(&B[i+20]), s5);
        s6 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+24]), _mm256_loadu_pd(&B[i+24]), s6);
        s7 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+28]), _mm256_loadu_pd(&B[i+28]), s7);

        s8 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+32]), _mm256_loadu_pd(&B[i+32]), s8);
        s9 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+36]), _mm256_loadu_pd(&B[i+36]), s9);
        s10 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+40]), _mm256_loadu_pd(&B[i+40]), s10);
        s11 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+44]), _mm256_loadu_pd(&B[i+44]), s11);
        s12 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+48]), _mm256_loadu_pd(&B[i+48]), s12);
        s13 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+52]), _mm256_loadu_pd(&B[i+52]), s13);
        s14 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+56]), _mm256_loadu_pd(&B[i+56]), s14);
        s15 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+60]), _mm256_loadu_pd(&B[i+60]), s15);

        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+64]), _mm256_loadu_pd(&B[i+64]), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+68]), _mm256_loadu_pd(&B[i+68]), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+72]), _mm256_loadu_pd(&B[i+72]), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+76]), _mm256_loadu_pd(&B[i+76]), s3);
        s4 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+80]), _mm256_loadu_pd(&B[i+80]), s4);
        s5 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+84]), _mm256_loadu_pd(&B[i+84]), s5);
        s6 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+88]), _mm256_loadu_pd(&B[i+88]), s6);
        s7 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+92]), _mm256_loadu_pd(&B[i+92]), s7);

        s8 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+96]), _mm256_loadu_pd(&B[i+96]), s8);
        s9 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+100]), _mm256_loadu_pd(&B[i+100]), s9);
        s10 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+104]), _mm256_loadu_pd(&B[i+104]), s10);
        s11 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+108]), _mm256_loadu_pd(&B[i+108]), s11);
        s12 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+112]), _mm256_loadu_pd(&B[i+112]), s12);
        s13 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+116]), _mm256_loadu_pd(&B[i+116]), s13);
        s14 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+120]), _mm256_loadu_pd(&B[i+120]), s14);
        s15 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+124]), _mm256_loadu_pd(&B[i+124]), s15);
    }

    // 16x unrolling
    for (; i + 64 <= N; i += 64) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+0]), _mm256_loadu_pd(&B[i+0]), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+4]), _mm256_loadu_pd(&B[i+4]), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+8]), _mm256_loadu_pd(&B[i+8]), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+12]), _mm256_loadu_pd(&B[i+12]), s3);
        s4 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+16]), _mm256_loadu_pd(&B[i+16]), s4);
        s5 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+20]), _mm256_loadu_pd(&B[i+20]), s5);
        s6 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+24]), _mm256_loadu_pd(&B[i+24]), s6);
        s7 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+28]), _mm256_loadu_pd(&B[i+28]), s7);
        s8 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+32]), _mm256_loadu_pd(&B[i+32]), s8);
        s9 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+36]), _mm256_loadu_pd(&B[i+36]), s9);
        s10 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+40]), _mm256_loadu_pd(&B[i+40]), s10);
        s11 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+44]), _mm256_loadu_pd(&B[i+44]), s11);
        s12 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+48]), _mm256_loadu_pd(&B[i+48]), s12);
        s13 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+52]), _mm256_loadu_pd(&B[i+52]), s13);
        s14 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+56]), _mm256_loadu_pd(&B[i+56]), s14);
        s15 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+60]), _mm256_loadu_pd(&B[i+60]), s15);
    }

    for (; i + 4 <= N; i += 4) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i]), _mm256_loadu_pd(&B[i]), s0);
    }

    // Reduce 16 accumulators
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    s4 = _mm256_add_pd(_mm256_add_pd(s4, s5), _mm256_add_pd(s6, s7));
    s8 = _mm256_add_pd(_mm256_add_pd(s8, s9), _mm256_add_pd(s10, s11));
    s12 = _mm256_add_pd(_mm256_add_pd(s12, s13), _mm256_add_pd(s14, s15));

    s0 = _mm256_add_pd(_mm256_add_pd(s0, s4), _mm256_add_pd(s8, s12));

    __m128d lo = _mm256_castpd256_pd128(s0);
    __m128d hi = _mm256_extractf128_pd(s0, 1);
    lo = _mm_add_pd(lo, hi);
    double result = _mm_cvtsd_f64(_mm_add_pd(lo, _mm_unpackhi_pd(lo, lo)));

    for (; i < N; ++i) result += A[i] * B[i];

    munmap((void*)A, size);
    munmap((void*)B, size);
    close(fd_a);
    close(fd_b);

    std::string out = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    int fd = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write(fd, &result, 8);
    close(fd);
    return out;
}

} // namespace solution
