# gpu-bundle-adjustment

Bundle adjustment jointly refines camera poses and 3D points so their projections match image observations. On large photo-collections this means solving millions of residual equations without forming the full Jacobian matrix.

This repository implements an FP64 Levenberg-Marquardt solver for BAL datasets. CUDA edge kernels evaluate each observation's residual and analytic Jacobian and accumulate the normal-equation blocks. A batched 9x9 Cholesky handles camera blocks. The reduced camera system uses the camera co-visibility graph, with sparse host assembly and CHOLMOD factorization where available; an Eigen fallback and the original dense path remain selectable.

Ceres provides an independent solver reference. Tests also compare the batched Cholesky and sparse reduced-system solve against Eigen.

## The scaling result is a loss, with a useful diagnosis

On the recorded dense reduced-system path, Ceres won wall time on both large BAL problems:

| Dataset | Cameras | Ceres median | GPU solver median | GPU slowdown |
|---|--:|--:|--:|--:|
| Trafalgar-257 | 257 | 17.654 s | 30.646 s | 1.74x |
| Dubrovnik-356 | 356 | 25.782 s | 71.735 s | 2.78x |

The GPU solver nevertheless reached a lower final objective on both: `96,519.6475` versus Ceres's `96,656.0529` on Trafalgar, and `490,690.4308` versus `493,930.9658` on Dubrovnik. Its edge computation and optimization trajectory were useful; dense host assembly and factorization consumed 60% to 80% of solver time.

The sparse block-CSR reduced-system path landed later and passes the same correctness references. **No sparse-path scaling time is claimed yet.** The table above remains the dense path's measured record, not a proxy for the newer implementation.

On two small problems, the dense-path GPU solver had best-of-seven wins of `4.5x` and `2.3x`, but the medians were much closer and CPU-frequency-sensitive. Those small-problem results and all raw timings are documented in [docs/RUNGS.md](docs/RUNGS.md).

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
