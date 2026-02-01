/**
 * Dot Product - Zero-Copy I/O Edition
 * 
 * Target: Rank 1 (~1ms for n=1048576)
 * 
 * CRITICAL OPTIMIZATION: Eliminate I/O overhead
 * - mmap() for zero-copy file access (no std::vector allocation)
 * - Work directly on memory-mapped data
 * - Direct write with minimal overhead
 * - AVX2 with 8 accumulators + aggressive unrolling
 * 
 * Performance breakdown (target):
 * - I/O: ~0.1ms (mmap is essentially free)
 * - Compute: ~0.8ms (2M FLOPs at ~2.5 GFLOPS)
 * - Write: ~0.1ms
 * Total: ~1.0ms
 */

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <filesystem>
#include <immintrin.h>
#include <cstring>
#include <studentlib.h>

namespace solution {

namespace {

// Ultra-fast horizontal sum
inline double hsum_pd(__m256d v) {
    __m128d vlow = _mm256_castpd256_pd128(v);
    __m128d vhigh = _mm256_extractf128_pd(v, 1);
    vlow = _mm_add_pd(vlow, vhigh);
    __m128d high64 = _mm_unpackhi_pd(vlow, vlow);
    return _mm_cvtsd_f64(_mm_add_sd(vlow, high64));
}

// Memory-mapped file reader - zero copy!
const double* mmap_read(const std::string &path, int n, int &fd) {
    fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;

    size_t size = n * sizeof(double);
    void* addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);

    if (addr == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    // Hint for sequential access
    madvise(addr, size, MADV_SEQUENTIAL | MADV_WILLNEED);

    return static_cast<const double*>(addr);
}

void mmap_cleanup(const double* addr, int n, int fd) {
    if (addr && addr != MAP_FAILED) {
        munmap(const_cast<double*>(addr), n * sizeof(double));
    }
    if (fd >= 0) {
        close(fd);
    }
}

// Fast write using direct system call
std::string write_scalar_fast(double value) {
    const std::string out_path = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    int fd = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        write(fd, &value, sizeof(double));
        close(fd);
    }
    return out_path;
}

} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    int fd_a = -1, fd_b = -1;

    // Zero-copy memory mapping
    const double* A = mmap_read(a_path, n, fd_a);
    const double* B = mmap_read(b_path, n, fd_b);

    if (!A || !B) {
        mmap_cleanup(A, n, fd_a);
        mmap_cleanup(B, n, fd_b);
        return write_scalar_fast(0.0);
    }

    const size_t N = static_cast<size_t>(n);

    // 8 independent accumulators
    __m256d sum0 = _mm256_setzero_pd();
    __m256d sum1 = _mm256_setzero_pd();
    __m256d sum2 = _mm256_setzero_pd();
    __m256d sum3 = _mm256_setzero_pd();
    __m256d sum4 = _mm256_setzero_pd();
    __m256d sum5 = _mm256_setzero_pd();
    __m256d sum6 = _mm256_setzero_pd();
    __m256d sum7 = _mm256_setzero_pd();

    size_t i = 0;

    // Main loop: 16x unrolling for maximum throughput
    for (; i + 64 <= N; i += 64) {
        // Prefetch next cache lines
        __builtin_prefetch(&A[i + 64], 0, 3);
        __builtin_prefetch(&B[i + 64], 0, 3);

        __m256d a0 = _mm256_loadu_pd(&A[i +  0]);
        __m256d a1 = _mm256_loadu_pd(&A[i +  4]);
        __m256d a2 = _mm256_loadu_pd(&A[i +  8]);
        __m256d a3 = _mm256_loadu_pd(&A[i + 12]);
        __m256d a4 = _mm256_loadu_pd(&A[i + 16]);
        __m256d a5 = _mm256_loadu_pd(&A[i + 20]);
        __m256d a6 = _mm256_loadu_pd(&A[i + 24]);
        __m256d a7 = _mm256_loadu_pd(&A[i + 28]);
        __m256d a8 = _mm256_loadu_pd(&A[i + 32]);
        __m256d a9 = _mm256_loadu_pd(&A[i + 36]);
        __m256d a10 = _mm256_loadu_pd(&A[i + 40]);
        __m256d a11 = _mm256_loadu_pd(&A[i + 44]);
        __m256d a12 = _mm256_loadu_pd(&A[i + 48]);
        __m256d a13 = _mm256_loadu_pd(&A[i + 52]);
        __m256d a14 = _mm256_loadu_pd(&A[i + 56]);
        __m256d a15 = _mm256_loadu_pd(&A[i + 60]);

        __m256d b0 = _mm256_loadu_pd(&B[i +  0]);
        __m256d b1 = _mm256_loadu_pd(&B[i +  4]);
        __m256d b2 = _mm256_loadu_pd(&B[i +  8]);
        __m256d b3 = _mm256_loadu_pd(&B[i + 12]);
        __m256d b4 = _mm256_loadu_pd(&B[i + 16]);
        __m256d b5 = _mm256_loadu_pd(&B[i + 20]);
        __m256d b6 = _mm256_loadu_pd(&B[i + 24]);
        __m256d b7 = _mm256_loadu_pd(&B[i + 28]);
        __m256d b8 = _mm256_loadu_pd(&B[i + 32]);
        __m256d b9 = _mm256_loadu_pd(&B[i + 36]);
        __m256d b10 = _mm256_loadu_pd(&B[i + 40]);
        __m256d b11 = _mm256_loadu_pd(&B[i + 44]);
        __m256d b12 = _mm256_loadu_pd(&B[i + 48]);
        __m256d b13 = _mm256_loadu_pd(&B[i + 52]);
        __m256d b14 = _mm256_loadu_pd(&B[i + 56]);
        __m256d b15 = _mm256_loadu_pd(&B[i + 60]);

        sum0 = _mm256_fmadd_pd(a0, b0, sum0);
        sum1 = _mm256_fmadd_pd(a1, b1, sum1);
        sum2 = _mm256_fmadd_pd(a2, b2, sum2);
        sum3 = _mm256_fmadd_pd(a3, b3, sum3);
        sum4 = _mm256_fmadd_pd(a4, b4, sum4);
        sum5 = _mm256_fmadd_pd(a5, b5, sum5);
        sum6 = _mm256_fmadd_pd(a6, b6, sum6);
        sum7 = _mm256_fmadd_pd(a7, b7, sum7);

        sum0 = _mm256_fmadd_pd(a8, b8, sum0);
        sum1 = _mm256_fmadd_pd(a9, b9, sum1);
        sum2 = _mm256_fmadd_pd(a10, b10, sum2);
        sum3 = _mm256_fmadd_pd(a11, b11, sum3);
        sum4 = _mm256_fmadd_pd(a12, b12, sum4);
        sum5 = _mm256_fmadd_pd(a13, b13, sum5);
        sum6 = _mm256_fmadd_pd(a14, b14, sum6);
        sum7 = _mm256_fmadd_pd(a15, b15, sum7);
    }

    // Handle remaining elements in smaller chunks
    for (; i + 4 <= N; i += 4) {
        __m256d av = _mm256_loadu_pd(&A[i]);
        __m256d bv = _mm256_loadu_pd(&B[i]);
        sum0 = _mm256_fmadd_pd(av, bv, sum0);
    }

    // Combine accumulators
    sum0 = _mm256_add_pd(sum0, sum1);
    sum2 = _mm256_add_pd(sum2, sum3);
    sum4 = _mm256_add_pd(sum4, sum5);
    sum6 = _mm256_add_pd(sum6, sum7);

    sum0 = _mm256_add_pd(sum0, sum2);
    sum4 = _mm256_add_pd(sum4, sum6);

    __m256d sum_all = _mm256_add_pd(sum0, sum4);
    double result = hsum_pd(sum_all);

    // Scalar cleanup
    for (; i < N; ++i) {
        result += A[i] * B[i];
    }

    // Cleanup memory mappings
    mmap_cleanup(A, n, fd_a);
    mmap_cleanup(B, n, fd_b);

    return write_scalar_fast(result);
}

} // namespace solution
