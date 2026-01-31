/**
 * Dot Product - Highly Optimized SIMD Implementation with FMA
 * 
 * Optimizations Applied:
 * 1. AVX2 256-bit vectors processing 4 doubles per instruction
 * 2. 4 independent accumulators to break dependency chains
 * 3. FMA (Fused Multiply-Add) for better precision and throughput
 * 4. 4x loop unrolling (16 elements per iteration)
 * 5. Single horizontal reduction AFTER the main loop
 * 6. Software prefetching for upcoming data
 * 
 * Key Insight: Using multiple accumulators allows the CPU to execute
 * FMA operations in parallel since they don't depend on each other.
 * Only at the end do we combine them, amortizing the reduction cost.
 * 
 * Target: Intel Xeon Bronze 3204 with AVX2 + FMA support
 */

#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <studentlib.h>
#include <immintrin.h>  // AVX2 + FMA intrinsics

namespace solution {
namespace {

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

/**
 * Horizontal sum of a __m256d vector
 * Reduces 4 doubles to a single double scalar
 * 
 * Method: 
 * 1. Extract high 128-bit lane
 * 2. Add to low 128-bit lane
 * 3. Horizontal add within 128-bit register
 */
inline double hsum_pd(__m256d v) {
    // Step 1: Add high 128 bits to low 128 bits
    __m128d vlow  = _mm256_castpd256_pd128(v);        // Low 128 bits
    __m128d vhigh = _mm256_extractf128_pd(v, 1);      // High 128 bits
    __m128d sum128 = _mm_add_pd(vlow, vhigh);         // Sum of pairs
    
    // Step 2: Horizontal add within 128-bit register
    __m128d sum64 = _mm_hadd_pd(sum128, sum128);      // Final sum
    
    return _mm_cvtsd_f64(sum64);
}

/**
 * SIMD Dot Product with FMA and Multiple Accumulators
 * 
 * Strategy:
 * - Use 4 independent vector accumulators (sum0, sum1, sum2, sum3)
 * - Each accumulator processes non-overlapping data
 * - FMA: sum = a * b + sum (single instruction)
 * - Combine accumulators only after all iterations
 * - This maximizes instruction-level parallelism
 */
double dotproduct_simd_fma(const double* __restrict__ A, 
                           const double* __restrict__ B, 
                           size_t n) {
    const size_t AVX_WIDTH = 4;      // 4 doubles per __m256d
    const size_t UNROLL_FACTOR = 4;  // 4 independent accumulators
    const size_t BLOCK_SIZE = AVX_WIDTH * UNROLL_FACTOR;  // 16 elements per iteration
    
    // Initialize 4 independent vector accumulators to zero
    // This breaks the dependency chain - each accumulator can be updated independently
    __m256d sum0 = _mm256_setzero_pd();
    __m256d sum1 = _mm256_setzero_pd();
    __m256d sum2 = _mm256_setzero_pd();
    __m256d sum3 = _mm256_setzero_pd();
    
    size_t i = 0;
    
    // Main SIMD loop: 4x unrolled with FMA
    // Processing 16 doubles per iteration with 4 independent FMA chains
    for (; i + BLOCK_SIZE <= n; i += BLOCK_SIZE) {
        // Prefetch data for next iteration
        _mm_prefetch(reinterpret_cast<const char*>(&A[i + 32]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&B[i + 32]), _MM_HINT_T0);
        
        // Load 4 vectors from A
        __m256d a0 = _mm256_loadu_pd(&A[i]);
        __m256d a1 = _mm256_loadu_pd(&A[i + 4]);
        __m256d a2 = _mm256_loadu_pd(&A[i + 8]);
        __m256d a3 = _mm256_loadu_pd(&A[i + 12]);
        
        // Load 4 vectors from B
        __m256d b0 = _mm256_loadu_pd(&B[i]);
        __m256d b1 = _mm256_loadu_pd(&B[i + 4]);
        __m256d b2 = _mm256_loadu_pd(&B[i + 8]);
        __m256d b3 = _mm256_loadu_pd(&B[i + 12]);
        
        // FMA: sum = a * b + sum
        // Each FMA is independent, enabling out-of-order execution
        sum0 = _mm256_fmadd_pd(a0, b0, sum0);
        sum1 = _mm256_fmadd_pd(a1, b1, sum1);
        sum2 = _mm256_fmadd_pd(a2, b2, sum2);
        sum3 = _mm256_fmadd_pd(a3, b3, sum3);
    }
    
    // Secondary SIMD loop: handle remaining vectors (4 elements at a time)
    for (; i + AVX_WIDTH <= n; i += AVX_WIDTH) {
        __m256d a = _mm256_loadu_pd(&A[i]);
        __m256d b = _mm256_loadu_pd(&B[i]);
        sum0 = _mm256_fmadd_pd(a, b, sum0);
    }
    
    // Combine the 4 vector accumulators into one
    // Do this AFTER the loop to minimize reduction overhead
    __m256d sum01 = _mm256_add_pd(sum0, sum1);
    __m256d sum23 = _mm256_add_pd(sum2, sum3);
    __m256d sum_all = _mm256_add_pd(sum01, sum23);
    
    // Horizontal reduction: reduce vector to scalar
    double result = hsum_pd(sum_all);
    
    // Scalar cleanup loop: handle remaining elements (0-3 elements)
    for (; i < n; ++i) {
        result += A[i] * B[i];
    }
    
    return result;
}

} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    auto a = read_vec(a_path, n);
    auto b = read_vec(b_path, n);

    // Execute optimized SIMD dot product with FMA
    double acc = dotproduct_simd_fma(a.data(), b.data(), static_cast<size_t>(n));

    return write_scalar(acc);
}
} // namespace solution
