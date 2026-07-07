# ⚡ SIMD-Optimized Dot Product

Ultra-optimized dense dot product kernel using AVX2 + FMA with 16 independent accumulators, memory-mapped I/O, and 128-element loop unrolling, targeting Intel Xeon processors.

## Overview

This project implements a high-throughput BLAS Level-1 dot product (`result = Σ A[i]·B[i]`) for double-precision arrays. The implementation leverages:

- **16 Independent FMA Accumulators** — fully saturates the FMA pipeline by hiding 4–5 cycle latency across independent dependency chains
- **Memory-Mapped I/O (`mmap` + `MAP_POPULATE`)** — zero-copy file access with pre-faulted pages to eliminate page faults during computation
- **128-Element Unrolled Main Loop** — processes 1 KB per iteration, maximizing instruction-level parallelism
- **Optimized Tree Reduction** — avoids high-latency `hadd` instructions; uses tree-structured `add` for horizontal sum

## Target Architecture

| Component | Specification |
|-----------|--------------|
| **CPU** | Intel Xeon Bronze 3204 (6 cores @ 1.9 GHz) |
| **Memory** | 16 GB DDR4 2666 MHz RDIMM ECC |
| **SIMD** | AVX2 (256-bit), FMA3 |
| **FMA** | Latency: 4–5 cycles, Throughput: 2/cycle |

## Build & Run

```bash
# One-step build and test
./runner_script.sh

# Manual build
mkdir -p build && cd build
cmake .. && make -j
./bin/tester 1048576 42   # <vector_length> <seed>
```

### Prerequisites

- GCC/G++ with C++17 support
- CMake ≥ 3.11
- CPU with AVX2 + FMA support
- Linux (uses POSIX `mmap`)

## Project Structure

```
├── CMakeLists.txt          # Root build configuration
├── include/
│   └── studentlib.h        # Public API declaration
├── src/
│   ├── main.cpp            # Optimized dot product kernel
│   └── CMakeLists.txt      # Library build config
├── tester/
│   ├── tester.cpp          # Harness: generates inputs, verifies output
│   └── CMakeLists.txt      # Tester build config
├── runner_script.sh        # Convenience build + run script
└── report.md               # Detailed optimization report
```

## Key Optimizations

### 1. 16 Independent Accumulators
```cpp
__m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
// ... s2 through s15
```
**Why 16?** FMA latency (5 cycles) × throughput (2/cycle) = 10 minimum accumulators to saturate. 16 provides headroom for scheduling variations.

### 2. Memory-Mapped File I/O
```cpp
const double* A = (const double*)mmap(nullptr, size, PROT_READ,
                                       MAP_PRIVATE | MAP_POPULATE, fd_a, 0);
```
- `MAP_POPULATE` pre-faults all pages — eliminates page faults during the hot loop
- Zero kernel-to-userspace buffer copy

### 3. Tree-Structured Horizontal Reduction
```cpp
// 16 → 4 → 1 vector using balanced adds (not hadd)
s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
// ... Final extract via _mm256_extractf128_pd + _mm_add_pd
```
Avoids `_mm_hadd_pd` (higher latency); minimizes dependency chain length.

### 4. Hierarchical Loop Structure
```
128 elements/iter (main) → 64 elements/iter → 4 elements/iter → scalar tail
```
Graceful degradation ensures SIMD usage for all input sizes.

## Performance Characteristics

| Metric | Value |
|--------|-------|
| Bytes per element | 16 (Read A + Read B) |
| FLOPs per element | 2 (multiply + add via FMA) |
| Arithmetic intensity | 0.125 FLOPs/byte |
| FMA utilization | ~100% of pipeline throughput |
| **Bottleneck** | **Memory bandwidth** |

## License

Academic project — IIIT Hyderabad, Software Systems for Programmers (SPP), Spring 2026.
