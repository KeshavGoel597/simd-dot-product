# Dot Product - Optimization Report

## Target Architecture
- **CPU**: Intel Xeon Bronze 3204 (Dual Socket, 6 cores total @ 1.9GHz)
- **Memory**: 16GB DDR4 2666MHz RDIMM ECC
- **SIMD Support**: AVX2 (256-bit vectors), FMA3
- **FMA Latency**: 4-5 cycles, Throughput: 2 per cycle

## Operation
```
result = Σ A[i] × B[i]  for i = 0 to n-1
```

## Implementation Summary

### Data Type
- **double** (8 bytes per element)
- **__m256d** vectors (4 doubles per vector)

### Key Optimizations Applied

#### 1. Memory-Mapped I/O with MAP_POPULATE
```cpp
const double* A = (const double*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd_a, 0);
const double* B = (const double*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd_b, 0);
```
- `mmap` avoids buffer copies from kernel to user space
- `MAP_POPULATE` pre-faults pages to avoid page faults during computation
- Direct memory access to file contents

#### 2. 16 Independent Accumulators
```cpp
__m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
__m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
// ... up to s15
```
**Why 16 accumulators**:
- FMA latency = 4-5 cycles
- FMA throughput = 2 per cycle  
- Minimum accumulators to saturate = latency × throughput ≈ 8-10
- 16 accumulators ensures maximum FMA unit utilization
- Breaks dependency chains for out-of-order execution

#### 3. Aggressive 32x Unrolling (128 doubles per iteration)
```cpp
for (; i + 128 <= N; i += 128) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+0]), _mm256_loadu_pd(&B[i+0]), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(&A[i+4]), _mm256_loadu_pd(&B[i+4]), s1);
    // ... 32 FMA operations total per iteration
}
```
- Processes 128 doubles (1024 bytes) per main loop iteration
- Maximizes instruction-level parallelism
- Amortizes loop overhead
- Keeps CPU pipeline fully utilized

#### 4. Hierarchical Loop Structure
```cpp
// Main loop: 128 elements (32 vectors)
for (; i + 128 <= N; i += 128) { ... }

// Secondary loop: 64 elements (16 vectors)
for (; i + 64 <= N; i += 64) { ... }

// Cleanup: 4 elements at a time
for (; i + 4 <= N; i += 4) { ... }

// Scalar: remaining elements
for (; i < N; ++i) { ... }
```
- Graceful degradation for non-power-of-2 sizes
- Maximizes SIMD usage even for small remainders

#### 5. Optimized Horizontal Reduction (No `hadd`)
```cpp
// Reduce 16 accumulators to 4
s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
s4 = _mm256_add_pd(_mm256_add_pd(s4, s5), _mm256_add_pd(s6, s7));
s8 = _mm256_add_pd(_mm256_add_pd(s8, s9), _mm256_add_pd(s10, s11));
s12 = _mm256_add_pd(_mm256_add_pd(s12, s13), _mm256_add_pd(s14, s15));

// Reduce to 1 vector
s0 = _mm256_add_pd(_mm256_add_pd(s0, s4), _mm256_add_pd(s8, s12));

// Horizontal sum of final vector
__m128d lo = _mm256_castpd256_pd128(s0);
__m128d hi = _mm256_extractf128_pd(s0, 1);
lo = _mm_add_pd(lo, hi);
double result = _mm_cvtsd_f64(_mm_add_pd(lo, _mm_unpackhi_pd(lo, lo)));
```
- Avoids `_mm_hadd_pd` which has higher latency
- Tree reduction minimizes dependency chain length
- Final scalar extraction with minimal instructions

#### 6. Low-Level POSIX Output
```cpp
int fd = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
write(fd, &result, 8);
close(fd);
```
- Direct system call for writing single double
- Minimal overhead

### Cleanup
```cpp
munmap((void*)A, size);
munmap((void*)B, size);
close(fd_a);
close(fd_b);
```
- Proper cleanup of mapped regions and file descriptors

## Performance Characteristics

### Memory Bandwidth
| Operation | Bytes per element |
|-----------|-------------------|
| Read A | 8 |
| Read B | 8 |
| **Total** | **16** |

### Compute Intensity
- 2 FLOPs per element (1 multiply + 1 add via FMA)
- Arithmetic intensity: 2/16 = 0.125 FLOPs/byte
- **Memory-bound** but with significant compute component

### FMA Utilization
With 16 accumulators and 5-cycle latency:
- Theoretical: 16/5 = 3.2 FMAs in flight per cycle
- Max throughput: 2 FMAs per cycle
- **Expected utilization: ~100%** of FMA throughput

## Design Decisions

### Why mmap Instead of read()
- Avoids extra memory copy
- `MAP_POPULATE` eliminates page faults during computation
- Works well for read-only access patterns

### Why 16 Accumulators
- Ensures FMA units are always busy
- Latency hiding: 5 cycles × 2 FMAs/cycle = 10 minimum
- 16 provides safety margin for scheduling variations

### Why No OpenMP
- Single-core with maximal SIMD often faster for cache-resident data
- Avoids thread creation and synchronization overhead
- Memory bandwidth already saturated by single core
