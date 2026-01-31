# Dot Product SIMD Optimization Report

## Target Architecture
- **CPU**: Intel Xeon Bronze 3204 (Dual Processors)
- **Memory**: 16GB DDR4 2666MHz RDIMM ECC
- **SIMD Support**: AVX2 (256-bit vectors), FMA3

## Operation
```
result = Σ A[i] × B[i]  for i = 0 to n-1
```

## Optimization Techniques Applied

### 1. AVX2 + FMA Vectorization
- **Vector Width**: 256 bits = 4 doubles per `__m256d` register
- **FMA Instruction**: `_mm256_fmadd_pd(a, b, sum)` computes `a × b + sum` in single cycle
- FMA provides:
  - Better precision (single rounding instead of two)
  - Higher throughput (fused operation)

### 2. Multiple Accumulators (Critical Optimization)
```cpp
// 4 independent accumulator vectors
__m256d sum0 = _mm256_setzero_pd();
__m256d sum1 = _mm256_setzero_pd();
__m256d sum2 = _mm256_setzero_pd();
__m256d sum3 = _mm256_setzero_pd();

// In the loop:
sum0 = _mm256_fmadd_pd(a0, b0, sum0);  // Independent
sum1 = _mm256_fmadd_pd(a1, b1, sum1);  // Independent
sum2 = _mm256_fmadd_pd(a2, b2, sum2);  // Independent
sum3 = _mm256_fmadd_pd(a3, b3, sum3);  // Independent
```

**Why this matters**:
- FMA has latency of 4-5 cycles on Skylake/Cascade Lake
- With single accumulator: CPU must wait for previous FMA to complete
- With 4 accumulators: 4 independent dependency chains
- Allows 4 FMAs to be in flight simultaneously
- Achieves near-peak FMA throughput

### 3. Loop Unrolling (4x Factor)
```cpp
// Process 16 elements per iteration (4 vectors × 4 doubles)
for (; i + BLOCK_SIZE <= n; i += BLOCK_SIZE) {
    // Load 4 vectors from A
    // Load 4 vectors from B
    // 4 independent FMA operations
}
```

**Benefits**:
- Amortizes loop overhead
- Maximizes instruction-level parallelism
- Better instruction scheduling

### 4. Deferred Horizontal Reduction
```cpp
// AFTER the main loop (not inside!):
__m256d sum01 = _mm256_add_pd(sum0, sum1);
__m256d sum23 = _mm256_add_pd(sum2, sum3);
__m256d sum_all = _mm256_add_pd(sum01, sum23);
double result = hsum_pd(sum_all);  // Final horizontal sum
```

**Why outside the loop**:
- Horizontal reduction is expensive (crosses vector lanes)
- Doing it once at the end amortizes the cost over all iterations
- Inside the loop would create a serial bottleneck

### 5. Efficient Horizontal Sum
```cpp
inline double hsum_pd(__m256d v) {
    __m128d vlow  = _mm256_castpd256_pd128(v);       // Extract low 128 bits
    __m128d vhigh = _mm256_extractf128_pd(v, 1);    // Extract high 128 bits
    __m128d sum128 = _mm_add_pd(vlow, vhigh);       // 2 doubles
    __m128d sum64 = _mm_hadd_pd(sum128, sum128);    // Final sum
    return _mm_cvtsd_f64(sum64);
}
```

### 6. Software Prefetching
```cpp
_mm_prefetch(reinterpret_cast<const char*>(&A[i + 32]), _MM_HINT_T0);
_mm_prefetch(reinterpret_cast<const char*>(&B[i + 32]), _MM_HINT_T0);
```

## Performance Analysis

### Theoretical Peak
- **FMA throughput**: 2 FMAs per cycle (Skylake and later)
- **FMA latency**: 4-5 cycles
- **Required accumulators to saturate**: latency × throughput = ~8-10
- **Our implementation**: 4 accumulators (good utilization)

### Arithmetic Intensity
- Operations: 2n FLOPs (n multiplies + n adds, or n FMAs)
- Memory: 2 × 8 × n bytes (read A and B)
- Intensity = 2n / 16n = 0.125 FLOP/byte
- **Conclusion**: Memory-bound for large arrays

### Memory Access Pattern
- Sequential access to A and B (cache-friendly)
- No output array (reduction to scalar)
- Good spatial locality

## Code Structure

```cpp
double dotproduct_simd_fma(const double* A, const double* B, size_t n) {
    // Initialize 4 vector accumulators
    __m256d sum0, sum1, sum2, sum3 = _mm256_setzero_pd();
    
    // Main unrolled SIMD loop with FMA
    for (i = 0; i + 16 <= n; i += 16) {
        // Prefetch
        // Load 4 vectors from each array
        // 4 independent FMA operations
    }
    
    // Secondary SIMD loop (4 elements)
    for (; i + 4 <= n; i += 4) { ... }
    
    // Combine accumulators (outside loop!)
    // Horizontal reduction
    
    // Scalar cleanup (0-3 elements)
    for (; i < n; ++i) { result += A[i] * B[i]; }
    
    return result;
}
```

## Compiler Flags
- `-ffast-math`: Enables FMA and reassociation
- `-march=native`: Enables AVX2/FMA for target CPU
- `-funroll-loops`: Additional compiler unrolling

## Expected Speedup
- **Baseline (scalar)**: 1x
- **AVX2 vectorization only**: ~4x
- **AVX2 + single accumulator**: ~1-2x (latency bound)
- **AVX2 + 4 accumulators + FMA**: ~6-8x (near optimal)

## Key Insights

1. **Multiple accumulators are essential** for reduction operations
2. **FMA provides both speed and precision benefits**
3. **Horizontal reduction should be deferred** to the end
4. **Loop unrolling complements multiple accumulators**

## Future Optimizations
1. **8 accumulators**: Could saturate FMA units on newer CPUs
2. **OpenMP reduction**: Parallelize across cores with `#pragma omp parallel for reduction`
3. **Kahan summation**: If numerical precision is critical (trades speed for accuracy)
