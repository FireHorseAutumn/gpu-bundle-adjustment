# Record

The full record for gpu-bundle-adjustment (A3 BAL-scale GPU BA): the claims, the kill criterion,
the precision experiment, both BAL tables with every caveat, and the fix
path. The README carries the headline; this file carries the evidence.
Small-problem table: interleaved best-of-7, Ryzen 9 8940HX (32 threads,
powersave governor; absolute numbers move ~2x with CPU frequency state) +
RTX 5060 Laptop (sm_120), CUDA 13.2, FP64 throughout. Scaling table: seven
interleaved pairs per dataset, idle machine, governor and platform profile
pinned to performance, benchmarks confined to 15 physical cores (Ceres
threads=30, last core quarantined for a busy-polling input daemon), kernel
7.2.15.

## Claims

- Edge-parallel Schur complement beats Ceres SPARSE_SCHUR on BAL-scale and
  streaming/windowed problems.
- Fused residual/J^T J accumulation wins by memory traffic alone.

## Kill criterion

- If Ceres wins on BAL datasets at any size you test, publish the table. The
  old pipeline's lesson: Ceres did 40k residuals in 0.26 s: algorithmic
  improvement beats hardware. Do not benchmark against a 4-camera toy.

## Precision experiment: FP8/FP4 storage, DEAD, negative result

Question: can problem data live in FP8 (e4m3/e5m2) or FP4 (e2m1) with
per-tensor scale factors, TRT-style, while the optimizer runs in FP32/FP64?
Tested at storage level only (quantize BAL inputs, run unmodified Ceres
oracle); no GPU kernel was built.

Method: `tools/quantize_bal.cu` (hardware-exact grids via CUDA 13.2
`cuda_fp8.h`/`cuda_fp4.h` host conversions) + `tools/fp8_residual_probe.cu`
(per-observation residual error vs the double reference, explicit
overflow/NaN counting). Raw results: `data/quantized/results_*.jsonl`.

Verdict: **gate failed by 2 to 3 orders of magnitude; do not build the GPU
variant.**

| dataset (oracle cost) | precision | scale | final cost | result |
|---|---|---|---|---|
| p16 (18033.9) | fp32 | - | 18033.90 | control ✓ |
| p16 | fp16 | none | 18298.02 | SURVIVES (+1.5%, same 7 iters) |
| p16 | bf16 | none | 36441.58 | converged, 2× cost (borderline) |
| p16 | e4m3 | auto | 4,425,457 | converged to noise floor (245×) |
| p16 | e5m2 | auto | 16,622,552 | converged to noise floor (922×) |
| p16 | fp4 | any | - | NO_CONVERGENCE |
| ladybug-49 (13344.3) | fp32 | - | 13344.32 | control ✓ |
| ladybug-49 | fp16 | none | 13368.57 | SURVIVES (+0.2%, same 32 iters) |
| ladybug-49 | bf16 | none | 14960.72 | converged, +12%, 43 iters |
| ladybug-49 | e4m3 | auto | 367,630 | NO_CONVERGENCE (27×) |
| ladybug-49 | e5m2 | auto | 1,376,951 | NO_CONVERGENCE (103×) |
| ladybug-49 | fp4 | any | - | FAILURE (Ceres aborts) |

Why it cannot work: BAL initial residuals are already ~7 px rms. e4m3 has a
12.5% relative ulp, so at |pixel| ≈ 350 the quantization step is ~32 px:
probe-measured median residual corruption 23.8 px (3.4× the signal). The
optimizer fits the quantization noise; the cost floor *is* the noise.
Scaling fixes range only; relative error is scale-invariant, so per-tensor
and per-channel (`auto9`) scales both fail identically. e5m2 (2 mantissa
bits) is strictly worse than e4m3 despite the bigger range; fp4 e2m1
(1 mantissa bit: 2 grid values per octave, 7 positive values total,
max 6.0) is coarser than the data itself.

The boundary is mantissa bits vs the noise floor: fp16 (10 bits -> ~0.2 px
error at |pixel| ≈ 400) sits under the 7 px signal and survives; bf16
(8 bits -> ~1.5 px) grazes it and pays 1.1 to 2× cost; e4m3 (3 bits ->
~24 px) exceeds it and collapses. The floor is absolute, set by pixel
magnitudes: a from-scratch problem with larger initial residuals would
stall at the same quantization floor after early progress.

Consequence: FP8/FP4 storage is dead for BA, but **fp16 storage of
problem data with fp32+ compute is viable**: halves memory traffic on the
observation arrays (the dominant footprint) at ≤1.5% cost. Available as a
kernel-level option when TODO 4 to 6 land, if bandwidth ever binds.

The lesson rhymes with the archived TensorRT detector failure: reduced
precision in measurement space silently relocates the objective's minimum.
The GPU solver (TODO 4 to 6) proceeds in FP32/FP64.

## GPU LM solver: vertical slice landed, beats Ceres on both test datasets

The solver TODOs are done: `include/gba/schur.cuh` (batched 9x9 Cholesky
factor/solve + 3x3 SPD inverse, one thread per block, non-SPD fails
loudly), `src/lm.cu` (LM with per-observation analytic-Jacobian edge
kernel; atomic accumulation into U/V/W blocks; Marquardt diagonal damping
with Nielsen gain-ratio accept/reject; device anomaly counter for
non-finite residuals/Jacobians and non-SPD V blocks), `tests/` (batched
Cholesky vs Eigen; finite-difference Jacobian check; cost/iteration gates
vs the Ceres oracle; launch-boundary regression at P > 262144; sparse
block-CSR assembly and solve vs a dense Eigen reference),
`benchmarks/bench_bal.cpp` (same JSON schema as bench_ceres).

v1 scope decision, superseded 2026-12-03: the reduced camera system S
was dense (9C x 9C), solved on the host with Eigen LLT. The dense-S
path was estimated to break around C~400; measured, it already loses at
C=257 (scaling table below). The named follow-up has now landed: sparse
block CSR over the camera graph (see the rung below), with the dense
path kept selectable. Remaining follow-ups, in order: S assembly on
device, cuSOLVER potrf for the factorization. S assembly runs on the
host with per-thread privatized copies (shared-S accumulation measured
~5x slower from cache-line ping-pong on the 9x9 block RMWs), dense and
sparse alike.

### BAL table: honest win/loss (TODO 8)

| dataset | solver | final cost | iters | total s | per-iter s |
|---|---|---|---|---|---|
| problem-16 (16 cam / 22106 pt / 83718 obs) | Ceres SPARSE_SCHUR | 18033.903510731627 | 7 | 1.509 | 0.216 |
| problem-16 | gba-gpu-lm | 18033.903480853227 | 9 | 0.336 | 0.037 |
| ladybug problem-49 (49 cam / 7776 pt / 31843 obs) | Ceres SPARSE_SCHUR | 13344.318399544838 | 32 | 1.616* | 0.050 |
| ladybug problem-49 | gba-gpu-lm | 13344.269750634063 | 22 | 0.780 | 0.035 |

\* ladybug Ceres best across 12 interleaved runs (2.246 median over the
first 5; the 7-run round never beat 1.776: the 1.616 came from the
earlier 5-run round, same conditions).

GPU wins both. Caveats, honestly:

- The earlier-recorded Ceres oracle runs (committed JSONs) were faster:
  0.552 s (p16) and 1.357 s (ladybug), than anything reproducible in
  that session (CPU frequency state). The GPU best still beats those
  numbers on both datasets.
- The win is the edge kernel, not the Schur solve: GPU residual+analytic
  Jacobian+J^T J accumulation costs ~0.06 s per whole solve (vs Ceres's
  autodiff residual evaluation dominating its timeline); host-side dense
  S assembly + LLT is ~60 to 80% of the GPU solver's time. At these sizes
  the total is small enough that the CPU-side Schur still wins the
  overall race.
- Medians are much closer than bests (p16: 0.91 vs 2.23; ladybug: 1.66
  vs 2.24): the GPU solver is more consistent because most of its work
  is off the frequency-lottery CPU.
- Phase breakdown is available via `bench_bal --verbose` (edge-accumulate
  / damp+Vinv / S assembly / S factor+backsub / trial cost).

## Scaling table: the win does not survive scale

Seven interleaved Ceres/GPU pairs per dataset, idle machine, governor and
platform profile pinned to performance. Benchmarks confined to 15 physical
cores (Ceres threads=30); the last core is quarantined for a busy-polling
input daemon. Kernel 7.2.15, CUDA 13.2, FP64 throughout. Round 1 of each
dataset caught post-boot OS housekeeping: kept in the range, disclosed,
not deleted. Raw JSONs in `build/scale-runs/` (regenerable), summary in
`data/scale_2026-11-07_summary.json`.

| dataset | solver | final cost | iters | best s | median s | worst s |
|---|---|---|---|---|---|---|
| trafalgar problem-257 (257 cam / 65132 pt / 225911 obs) | Ceres SPARSE_SCHUR | 96656.0529 | 51 | 17.168 | 17.654 | 39.940* |
| trafalgar problem-257 | gba-gpu-lm | 96519.6475 | 50 | 30.143 | 30.646 | 196.165* |
| dubrovnik problem-356 (356 cam / 226730 pt / 1255268 obs) | Ceres SPARSE_SCHUR | 493930.9658 | 13 | 24.813 | 25.782 | 27.660 |
| dubrovnik problem-356 | gba-gpu-lm | 490690.4308 | 22 | 70.564 | 71.735 | 238.302* |

\* round 1 of 7, post-boot housekeeping. Rounds 2 to 7 span 17.17 to 18.53
(Ceres 257), 30.14 to 31.67 (GPU 257), 24.81 to 27.66 (Ceres 356),
70.56 to 73.56 (GPU 356).

The GPU loses at scale: 1.74x slower than Ceres on Trafalgar, 2.78x on
Dubrovnik (medians). The mechanism is the one the v1 scope note predicted:
dense host-side S is 9C x 9C, and assembly plus LLT already dominate at
C=257. The edge kernel is not the bottleneck. The CPU is.

Two facts that keep this honest:

- Every Trafalgar Ceres run hit the iteration cap (51 steps,
  NO_CONVERGENCE), cost flat at 96656.0529, on a quiet machine. That is
  Ceres solver behavior on this problem, not a measurement artifact.
- The GPU solver reaches the lower final cost on both datasets
  (96519.6 vs 96656.1; 490690.4 vs 493931.0). Its LM trajectory is
  better; its host linear algebra is slower. The fix path is unchanged:
  sparse block-CSR S, device assembly, cuSOLVER potrf.

An earlier scaling attempt ran under machine contention. None of its
numbers are published. The 16/49-camera table above stands as measured,
with its powersave caveat.

## Sparse block-CSR Schur (2026-12-03)

The measured fix for the scaling loss above. The reduced camera system S
lives in block CSR over the camera co-visibility graph: a stored 9x9
block (r,c), r >= c, per camera pair that co-observes a point, plus every
diagonal block (an unobserved camera still gets its damped diagonal).
The structure, the scalar CSC pattern, the symbolic factorization, and
the per-point assembly schedule are built once per solve. Per trial:
T_e = W_e V'^-1 and the S/rhs contributions accumulate into per-worker
privatized block values (same threading idiom as the dense path), the
damped U diagonal blocks are added, and the scalar lower triangle feeds
the sparse Cholesky through a precomputed slot map. A non-positive
pivot or a non-finite step fails the solve and escalates lambda: the
dense LLT's contract, unchanged. The dense path stays selectable
(`bench_bal --schur=dense`, `LMOptions::schur`).

The factorization engine is CHOLMOD's supernodal LL^T with AMD (the
same engine the oracle's SPARSE_SCHUR uses), with Eigen's simplicial
LDL^T as the configure-time fallback. The engine is not a detail:
Trafalgar-257 has 8027 9x9 blocks (24% of the dense lower triangle),
scalar nnz 640935, and its Cholesky fills to 1710630 (64% of dense);
Dubrovnik-356 has 34157 blocks (54%), scalar nnz 2753901. At that fill
a scalar simplicial factorization does dense-class work with no BLAS.
CHOLMOD integration notes: `cc.useGPU` must stay 0 (the stock build's
GPU offload of the supernodal factorization segfaults on this machine)
and `xdtype` is `CHOLMOD_REAL + CHOLMOD_DOUBLE` (passing
`CHOLMOD_DOUBLE` alone allocates a pattern-only matrix; its value array
is NULL). One run-config knob for the pinned session: the supernodal
numeric factorization routes its dense kernels through the flexiblas
default backend, and on this machine the default (the openblas-openmp
wrapper) is slow at these GEMM sizes regardless of thread count; the
serial OpenBLAS backend is the fast configuration (`FLEXIBLAS=
OPENBLAS-SERIAL`, or a flexiblasrc change). Record the backend in the
run config, the same class of measurement condition as the governor
pin. No diagnostic timings are published here; the pinned session
produces the numbers.

Correctness gates, all green:

- `test_sparse_schur`: chain-graph block count exact; assembly and rhs
  vs a dense Eigen reference (both below the 1e-9 gate); solve vs dense
  LLT (below the 1e-9 relative gate); repeat assembly bitwise identical;
  an indefinite system is rejected; an isolated camera keeps its damped
  diagonal block and gets an exactly-zero step.
- `test_vs_ceres` runs both paths on both datasets: gates (a)-(d) hold
  for sparse and dense alike (problem-16: final 18033.9035, 9 iters;
  ladybug-49: final 13344.269x, 22 iters; CONVERGENCE; zero anomalies),
  plus a sparse-vs-dense basin agreement gate at 1e-4 relative.
- The two convicted datasets, sparse vs dense vs the committed
  2026-11-07 record (final cost / iters / termination; times withheld,
  this machine is not pinned):

| dataset | solver | final cost | iters | termination |
|---|---|---|---|---|
| trafalgar-257 | Ceres oracle (committed) | 96656.05396 | 51 | NO_CONVERGENCE |
| trafalgar-257 | dense (committed) | 96519.64746 | 50 | MAX_ITERATIONS |
| trafalgar-257 | dense (today) | 96519.64750 | 50 | MAX_ITERATIONS |
| trafalgar-257 | sparse (CHOLMOD) | 96519.64749 | 50 | MAX_ITERATIONS |
| dubrovnik-356 | Ceres oracle (committed) | 493930.96577 | 13 | CONVERGENCE |
| dubrovnik-356 | dense (committed) | 490690.43066 | 22 | CONVERGENCE |
| dubrovnik-356 | dense (today) | 490690.43092 | 22 | CONVERGENCE |
| dubrovnik-356 | sparse (CHOLMOD) | 490690.43048 | 22 | CONVERGENCE |

Same basins (every GPU variant within 9e-10 relative of the committed
dense record, on both datasets; the Eigen-fallback engine's numbers land
in the same band), same iteration counts, same termination, and the
Trafalgar trajectories agree with the dense record to print precision
over all 50 iterations, accept/reject included. No new timing numbers
anywhere: the scaling table update waits for a pinned measurement
session.

## Admitted sparse scaling (2026-12-19)

Source `b167a9f`, CTest 4/4, FP64 throughout. MEAS-B admission passed
with 90.79 W minimum sustained GPU power and 350.9 GB/s standalone
triad. AC, the performance governor and platform profile, and TuneD
`throughput-performance` stayed pinned. Postflight found the GPU idle,
no browsers or containers, and only the driver's reliability clock-event
bit.

Both Ceres and the GPU sparse path used `FLEXIBLAS=OPENBLAS-SERIAL`.
Benchmarks ran on physical cores 0-14, Ceres used 30 threads, and the
busy-polling input daemon was confined to cpu31. Seven interleaved pairs
ran per dataset, with arm order alternating by round. Every cell is kept.

Primary sparse GPU versus Ceres:

| dataset | solver | best s | median s | worst s |
|---|---|--:|--:|--:|
| Trafalgar-257 | Ceres SPARSE_SCHUR | 9.616 | 9.792 | 12.959 |
| Trafalgar-257 | GPU sparse block CSR | 8.936 | 9.256 | 11.884 |
| Dubrovnik-356 | Ceres SPARSE_SCHUR | 20.956 | 21.392 | 23.367 |
| Dubrovnik-356 | GPU sparse block CSR | 33.030 | 33.967 | 37.323 |

The sparse GPU won all seven Trafalgar pairs. Its median was 5.5% below
Ceres. Dubrovnik remains a loss in all seven pairs, with GPU/Ceres median
ratio 1.5878.

A separate seven-pair control per dataset interleaved dense and sparse
GPU runs, again alternating arm order:

| dataset | solver | best s | median s | worst s |
|---|---|--:|--:|--:|
| Trafalgar-257 | GPU dense | 29.334 | 30.347 | 39.244 |
| Trafalgar-257 | GPU sparse control | 8.514 | 9.414 | 10.735 |
| Dubrovnik-356 | GPU dense | 64.377 | 67.556 | 71.751 |
| Dubrovnik-356 | GPU sparse control | 30.578 | 34.207 | 41.709 |

Sparse won every control pair. Dense/sparse median speedups were 3.2237x
on Trafalgar and 1.9749x on Dubrovnik, or 68.98% and 49.37% lower median
wall time.

All 56 runs matched the expected iteration counts and termination. Every
final cost stayed within 1e-6 relative of its recorded basin, and the
benchmark's device-anomaly gate stayed at zero. The summary generation
also checked 210 explicit trajectory and path assertions. No result was
removed as an outlier.

Median phase breakdown:

| dataset and path | edge accumulate s | damp + V inverse s | S assembly s | S factor + backsub s | trial cost s |
|---|---:|---:|---:|---:|---:|
| Trafalgar sparse primary | 0.291 | 0.030 | 2.623 | 5.875 | 0.038 |
| Trafalgar dense control | 0.327 | 0.034 | 4.934 | 25.040 | 0.038 |
| Dubrovnik sparse primary | 0.628 | 0.056 | 16.529 | 15.137 | 0.084 |
| Dubrovnik dense control | 0.631 | 0.056 | 29.908 | 36.467 | 0.086 |

At 356 cameras the edge kernels take 0.628 s while host S assembly takes
16.529 s. Device-side S assembly is justified next. Factorization and
back-substitution remain another 15.137 s, so cuSOLVER `potrf` stays the
following experiment.

Local raw JSON and verbose logs are in
`build/scale-runs-sparse-2026-12-19/`. The committed
`data/scale_2026-12-19_sparse_summary.json` contains every timing array,
final-cost array, paired ratio, phase median, binary hash, and admission
summary.

## Layout and build notes

- `include/gba/`: problem definition, edge/camera types (headers)
- `src/`: Schur kernels (.cu), LM driver, sparse Schur, BAL reader
- `tests/`: correctness vs Ceres on small BAL subsets
- `benchmarks/`: BAL leaderboard-style table; JSON out
- `data/`: BAL download script (public datasets)

No sibling repos; everything comes from public sources: CUDA toolkit,
Eigen, Ceres, BAL, SuiteSparse (optional; the sparse Schur falls back
to Eigen's simplicial LDL^T without it). The batched 9x9 Cholesky for
the camera blocks lives in-repo (`schur.cuh`). If the default g++ is
newer than nvcc supports, CMake prefers `g++-15` as the CUDA host
compiler, falling back to `-allow-unsupported-compiler` with
`-std=c++20`. If no BLAS dev package is installed, CMake points Ceres's
FindBLAS at the OpenBLAS runtime library directly.

## TODO (in order)

1. [x] `data/fetch_bal.sh`: pull BAL datasets (`smoke` | dataset names | `all` | URL)
2. [x] `src/bal_reader.cpp`: load BAL (.txt or .bz2) into SoA (`include/gba/bal_problem.hpp`)
3. [x] `benchmarks/bench_ceres.cpp`: Ceres SPARSE_SCHUR baseline + oracle:
      cross-checks the reader's initial cost against Ceres (exit 2 on mismatch),
      JSON out. Baseline uses all cores by default (`--threads` to override).
4. [x] `include/gba/schur.cuh`: block-diagonal C inverse; 9x9 camera blocks,
      batched Cholesky written in-repo
5. [x] `src/lm.cu`: LM loop with GPU Schur
6. [x] `tests/test_vs_ceres.cpp`: match Ceres cost on BAL subset
      (bench_ceres already provides the oracle numbers)
7. [x] `benchmarks/bench_bal.cpp`: full BAL table; JSON out
8. [x] README: BAL table with honest win/loss per dataset
