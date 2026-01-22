# Dot Product Template

Skeleton matching `gemm_template` but for computing a single dot product. Starter code is correct but naive.

## Build & run
```bash
./runner_script.sh
# manual
mkdir -p build && cd build
cmake .. && make -j
./bin/tester 1048576 42
```

Inputs are two vectors of length `n` stored as binary floats. Your `solution::compute` must return the path to a file containing one `float` with the dot product.
