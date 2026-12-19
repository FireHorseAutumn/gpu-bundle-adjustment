# gpu-bundle-adjustment

Bundle adjustment jointly refines camera poses and 3D points so their projections match image observations. On large photo-collections this means solving millions of residual equations without forming the full Jacobian matrix.

This repository implements an FP64 Levenberg-Marquardt solver for BAL datasets. CUDA edge kernels evaluate each observation's residual and analytic Jacobian and accumulate the normal-equation blocks. A batched 9x9 Cholesky handles camera blocks. The reduced camera system uses the camera co-visibility graph, with sparse host assembly and CHOLMOD factorization where available; an Eigen fallback and the original dense path remain selectable.

Ceres provides an independent solver reference. Tests also compare the batched Cholesky and sparse reduced-system solve against Eigen.

## Sparse Schur wins at 257 cameras and narrows the 356-camera loss

Seven interleaved pairs per dataset under MEAS-B admission produced these primary medians:

| Dataset | Cameras | Ceres median | Sparse GPU median | Result |
|---|--:|--:|--:|---|
| Trafalgar-257 | 257 | 9.792 s | 9.256 s | GPU 5.5% faster |
| Dubrovnik-356 | 356 | 21.392 s | 33.967 s | GPU 1.59x slower |

The sparse GPU won all seven Trafalgar pairs. Dubrovnik remains a loss against Ceres.

A separate seven-pair control per dataset measured sparse against dense directly:

| Dataset | Dense GPU median | Sparse GPU median | Dense/sparse speedup |
|---|--:|--:|--:|
| Trafalgar-257 | 30.347 s | 9.414 s | 3.22x |
| Dubrovnik-356 | 67.556 s | 34.207 s | 1.97x |

The GPU solver reached a lower final objective than Ceres on both: `96,519.6475` versus `96,656.0540` on Trafalgar, and `490,690.4308` versus `493,930.9658` on Dubrovnik. Every run kept the expected iteration count and termination state. CTest passed 4/4.

The remaining 356-camera cost is host work: sparse S assembly took 16.529 s at the median and factorization plus back-substitution took 15.137 s. Device-side S assembly is the next justified implementation step. cuSOLVER `potrf` follows it.

On two small problems, the dense-path GPU solver had best-of-seven wins of `4.5x` and `2.3x`, but the medians were much closer and CPU-frequency-sensitive. Those small-problem results, the full sparse arrays, and all configuration details are documented in [docs/RUNGS.md](docs/RUNGS.md).

## Precision is another hard boundary

Storing BAL problem data in FP8 or FP4 did not survive the recorded experiment:

- e4m3 storage reached `245x` the reference final cost on the small test problem.
- e5m2 reached `922x` that cost.
- FP4 e2m1 did not converge.
- FP16 storage survived, with final-cost increases of `0.2%` to `1.5%` on the tested problems.

These were storage-level experiments with FP64/FP32 optimization, not claims about a complete low-precision GPU solver. The residual-error analysis and every case are in [docs/RUNGS.md](docs/RUNGS.md).

## Validation

CTest has four test targets covering:

- Batched 9x9 Cholesky against Eigen.
- Cost and iteration behavior against Ceres on both reduced-system paths.
- The launch boundary above 262,144 observations.
- Sparse block-CSR assembly and solve against a dense Eigen reference.

Every Trafalgar Ceres run stopped at its 51-iteration limit with cost `96,656.0529`; this behavior reproduced on a quiet machine and was not treated as a timing artifact.

## Build and run

Requires CMake, a CUDA toolchain, Eigen3, and Ceres. BAL data are downloaded separately.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Fetch data with `data/fetch_bal.sh` using `smoke`, a dataset name, `all`, or a URL. The benchmark entry points are:

```bash
./build/bench_ceres
./build/bench_bal --verbose
./build/bench_bal --schur=dense
```

Raw runs are written under `data/`.

## Code and evidence

- `src/lm.cu`: CUDA edge kernels and Levenberg-Marquardt driver.
- `include/gba/schur.cuh`: batched small-matrix factorization.
- `include/gba/sparse_schur.hpp` and `src/sparse_schur.cpp`: sparse reduced camera system.
- `tools/`: problem-storage precision experiments.
- [docs/RUNGS.md](docs/RUNGS.md): all timing tables, solver caveats, precision failures, and the sparse-path design record.
