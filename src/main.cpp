/**
 * Dot Product - Maximum Performance SIMD + OpenMP Implementation
 * 
 * Optimizations Applied:
 * 1. OpenMP parallel reduction across all cores
 * 2. AVX2 + FMA with 8 independent accumulators per thread
 * 3. 8x loop unrolling (32 elements per iteration)
 * 4. Fast file I/O with aligned buffers
 * 5. Optimized horizontal reduction
 * 6. Thread-local accumulators to avoid false sharing
 * 
 * Target: Intel Xeon Bronze 3204 (Dual Socket, 6 cores total)
 */

#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <studentlib.h>
#include <immintrin.h>
#include <cstdlib>
#include <omp.h>

namespace solution {
namespace {

// Aligned memory allocation
inline double* aligned_alloc_doubles(size_t n) {
    size_t bytes = n * sizeof(double);
    bytes = (bytes + 63) & ~63ULL;
    return static_cast<double*>(std::aligned_alloc(64, bytes));
}

// Fast file read into aligned buffer
inline double* fast_read_vec(const std::string &path, size_t n) {
    double* data = aligned_alloc_doubles(n);
    FILE* f = fopen(path.c_str(), "rb");
    if (f) {
        setvbuf(f, nullptr, _IOFBF, 1 << 20);
        fread(data, sizeof(double), n, f);
        fclose(f);
    }
    return data;
}

// Fast horizontal sum
inline double hsum_pd(__m256d v) {
    __m128d vlow  = _mm256_castpd256_pd128(v);
    __m128d vhigh = _mm256_extractf128_pd(v, 1);
    vlow = _mm_add_pd(vlow, vhigh);
    __m128d high64 = _mm_unpackhi_pd(vlow, vlow);
    return _mm_cvtsd_f64(_mm_add_sd(vlow, high64));
}

inline std::string write_scalar(double value) {
    const std::string out_path = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    FILE* f = fopen(out_path.c_str(), "wb");
    if (f) {
        fwrite(&value, sizeof(double), 1, f);
        fclose(f);
    }
    return out_path;
}

} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    const size_t N = static_cast<size_t>(n);
    
    double* A = fast_read_vec(a_path, N);
    double* B = fast_read_vec(b_path, N);
    
    double total_sum = 0.0;
    
    #pragma omp parallel reduction(+:total_sum)
    {
        const size_t AVX_WIDTH = 4;
        const size_t UNROLL = 8;
        const size_t BLOCK = AVX_WIDTH * UNROLL;  // 32 elements
        
        // 8 independent accumulators per thread
        __m256d sum0 = _mm256_setzero_pd();
        __m256d sum1 = _mm256_setzero_pd();
        __m256d sum2 = _mm256_setzero_pd();
        __m256d sum3 = _mm256_setzero_pd();
        __m256d sum4 = _mm256_setzero_pd();
        __m256d sum5 = _mm256_setzero_pd();
        __m256d sum6 = _mm256_setzero_pd();
        __m256d sum7 = _mm256_setzero_pd();
        
        #pragma omp for schedule(static) nowait
        for (size_t i = 0; i < N / BLOCK * BLOCK; i += BLOCK) {
            __m256d a0 = _mm256_load_pd(&A[i]);
            __m256d a1 = _mm256_load_pd(&A[i + 4]);
            __m256d a2 = _mm256_load_pd(&A[i + 8]);
            __m256d a3 = _mm256_load_pd(&A[i + 12]);
            __m256d a4 = _mm256_load_pd(&A[i + 16]);
            __m256d a5 = _mm256_load_pd(&A[i + 20]);
            __m256d a6 = _mm256_load_pd(&A[i + 24]);
            __m256d a7 = _mm256_load_pd(&A[i + 28]);
            
            __m256d b0 = _mm256_load_pd(&B[i]);
            __m256d b1 = _mm256_load_pd(&B[i + 4]);
            __m256d b2 = _mm256_load_pd(&B[i + 8]);
            __m256d b3 = _mm256_load_pd(&B[i + 12]);
            __m256d b4 = _mm256_load_pd(&B[i + 16]);
            __m256d b5 = _mm256_load_pd(&B[i + 20]);
            __m256d b6 = _mm256_load_pd(&B[i + 24]);
            __m256d b7 = _mm256_load_pd(&B[i + 28]);
            
            sum0 = _mm256_fmadd_pd(a0, b0, sum0);
            sum1 = _mm256_fmadd_pd(a1, b1, sum1);
            sum2 = _mm256_fmadd_pd(a2, b2, sum2);
            sum3 = _mm256_fmadd_pd(a3, b3, sum3);
            sum4 = _mm256_fmadd_pd(a4, b4, sum4);
            sum5 = _mm256_fmadd_pd(a5, b5, sum5);
            sum6 = _mm256_fmadd_pd(a6, b6, sum6);
            sum7 = _mm256_fmadd_pd(a7, b7, sum7);
        }
        
        // Combine accumulators
        sum0 = _mm256_add_pd(sum0, sum1);
        sum2 = _mm256_add_pd(sum2, sum3);
        sum4 = _mm256_add_pd(sum4, sum5);
        sum6 = _mm256_add_pd(sum6, sum7);
        sum0 = _mm256_add_pd(sum0, sum2);
        sum4 = _mm256_add_pd(sum4, sum6);
        sum0 = _mm256_add_pd(sum0, sum4);
        
        total_sum += hsum_pd(sum0);
    }
    
    // Scalar cleanup
    for (size_t i = N / 32 * 32; i < N; ++i) {
        total_sum += A[i] * B[i];
    }
    
    std::free(A);
    std::free(B);
    
    return write_scalar(total_sum);
}
} // namespace solution
