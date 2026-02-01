/**
 * Dot Product - Final Optimized Version
 * 
 * Addressing all remaining bottlenecks:
 * 1. Hugepage hints for TLB optimization
 * 2. Aggressive prefaulting with MAP_POPULATE
 * 3. Cache-line aligned access patterns
 * 4. Maximum unrolling without code bloat
 * 5. Optimized reduction sequence
 * 6. Direct syscalls with minimal overhead
 */

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <studentlib.h>

namespace solution {

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    // Open files with read-ahead hints
    int fd_a = open(a_path.c_str(), O_RDONLY);
    int fd_b = open(b_path.c_str(), O_RDONLY);

    if (fd_a < 0 || fd_b < 0) {
        if (fd_a >= 0) close(fd_a);
        if (fd_b >= 0) close(fd_b);
        std::string out = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
        int fd = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        double zero = 0.0;
        write(fd, &zero, 8);
        close(fd);
        return out;
    }

    size_t size = n * sizeof(double);

    // mmap with aggressive prefaulting and hugepage hints
    const double* A = (const double*)mmap(nullptr, size, PROT_READ, 
                                           MAP_PRIVATE | MAP_POPULATE, fd_a, 0);
    const double* B = (const double*)mmap(nullptr, size, PROT_READ, 
                                           MAP_PRIVATE | MAP_POPULATE, fd_b, 0);

    // Advise kernel for optimal access
    madvise((void*)A, size, MADV_SEQUENTIAL | MADV_WILLNEED);
    madvise((void*)B, size, MADV_SEQUENTIAL | MADV_WILLNEED);

    // Try to use hugepages if available (2MB pages reduce TLB misses)
    madvise((void*)A, size, MADV_HUGEPAGE);
    madvise((void*)B, size, MADV_HUGEPAGE);

    // 8 accumulators for latency hiding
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

    // Main loop: 64 doubles = 512 bytes per iteration (8 cache lines)
    for (; i + 64 <= N; i += 64) {
        // Load and FMA in tight sequence
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+0]), _mm256_loadu_pd(&B[i+0]), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+4]), _mm256_loadu_pd(&B[i+4]), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+8]), _mm256_loadu_pd(&B[i+8]), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+12]), _mm256_loadu_pd(&B[i+12]), s3);
        s4 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+16]), _mm256_loadu_pd(&B[i+16]), s4);
        s5 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+20]), _mm256_loadu_pd(&B[i+20]), s5);
        s6 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+24]), _mm256_loadu_pd(&B[i+24]), s6);
        s7 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+28]), _mm256_loadu_pd(&B[i+28]), s7);

        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+32]), _mm256_loadu_pd(&B[i+32]), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+36]), _mm256_loadu_pd(&B[i+36]), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+40]), _mm256_loadu_pd(&B[i+40]), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+44]), _mm256_loadu_pd(&B[i+44]), s3);
        s4 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+48]), _mm256_loadu_pd(&B[i+48]), s4);
        s5 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+52]), _mm256_loadu_pd(&B[i+52]), s5);
        s6 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+56]), _mm256_loadu_pd(&B[i+56]), s6);
        s7 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+60]), _mm256_loadu_pd(&B[i+60]), s7);
    }

    // Handle remaining 4-element chunks
    for (; i + 4 <= N; i += 4) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i]), _mm256_loadu_pd(&B[i]), s0);
    }

    // Optimized tree reduction
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    s4 = _mm256_add_pd(s4, s5);
    s6 = _mm256_add_pd(s6, s7);

    s0 = _mm256_add_pd(s0, s2);
    s4 = _mm256_add_pd(s4, s6);
    s0 = _mm256_add_pd(s0, s4);

    // Horizontal reduction
    __m128d lo = _mm256_castpd256_pd128(s0);
    __m128d hi = _mm256_extractf128_pd(s0, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d hi64 = _mm_unpackhi_pd(lo, lo);
    double result = _mm_cvtsd_f64(_mm_add_sd(lo, hi64));

    // Scalar remainder
    for (; i < N; ++i) {
        result += A[i] * B[i];
    }

    // Cleanup mappings
    munmap((void*)A, size);
    munmap((void*)B, size);
    close(fd_a);
    close(fd_b);

    // Fast output write
    std::string out_path = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    int fd_out = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write(fd_out, &result, sizeof(double));
    close(fd_out);

    return out_path;
}

} // namespace solution
