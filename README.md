# Nested BBD Distributed Sparse LU Solver (`bbd` v0.2)

A distributed-memory sparse direct LU solver based on **Nested Edge-Cut Bordered Block Diagonal (BBD)** decomposition, designed for large-scale circuit simulation matrices and general unsymmetric sparse linear systems.

Each MPI rank runs as an independent process (`MPI_THREAD_FUNNELED`) with rank-local multi-threading over native C/C++ supernodal BLAS-3/LAPACK kernels.

## Key Features (v0.2)

- **Nested MPI + Intra-Rank Two-Level BBD Tree**
  - Keeps the cross-rank MPI tree compact (`--depth`) while automatically splitting each rank's local subtree (`--intra-depth auto`, `--intra-schedule ready`) so multi-core workers execute independent sub-leaves concurrently without increasing MPI traffic.
- **Persistent Factor & C Workspace Reuse**
  - `RankSession` and `BbdWorkspace` keep symbolic structures, factor storage, and numeric scratch buffers resident across repeated factorizations (`--persistent`, enabled by default), eliminating repeated `malloc`/`free` and page-fault overhead in transient/DC sweeps.
- **Supernodal BLAS-3 & Dense-Root LAPACK Kernels**
  - Native C11/C++17 symbolic elimination, MC64 weighted matching, Tarjan SCC BTF preprocessing, METIS/AMD local ordering, tiered supernode widths, 32M-entry panel staging, and dense-root `LAPACKE_dgetrf` / CBLAS `dtrsm` / `dgemm`.
  - Supports OpenBLAS, Intel MKL (`mkl_rt`), and AMD AOCL BLIS/FLAME with explicit effective BLAS thread control (`--blas-threads 1`).
- **Numerical Robustness**
  - Automatic relative-pivot retry (`--pivot-policy retry --pivot-retry-tols 0.1,1.0`), iterative refinement (`--refinement-steps`), and right-preconditioned GMRES-IR fallback (`--gmres-ir-steps`).
- **Optional v0.2 Scheduling & Communication Overlap**
  - **Chunked Schur Streaming (`--comm-overlap chunked`)**: partitions terminal row-tile Schur updates and overlaps `MPI_Isend`/`MPI_Irecv` with ongoing local compute while preserving `MPI_THREAD_FUNNELED` safety and bitwise-identical results.
  - **3-Stage FLOP Static Level Packing (`--level-schedule flop-lpt | flop-static`)**: models diagonal LU, panel solve, and Schur-update FLOPs during preprocessing to statically pack independent same-level supernodes across worker threads.

## Repository Layout

```text
.
├── CMakeLists.txt          # Native C11/C++17 kernel build (OpenMP + CBLAS/LAPACKE)
├── bin/bbdlu               # CLI entry point
├── include/                # C/C++ kernel headers
├── src/
│   ├── kernels.c           # Supernodal/column numeric LU, workspace & BLAS-3 panels
│   ├── csc.c, graph.c      # CSC utilities and graph primitives
│   ├── level_plan.inc      # Same-level 3-stage FLOP estimator & LPT/static packing
│   ├── symbolic.cpp        # Native symbolic elimination
│   ├── matching.cpp        # C++ MC64 weighted matching & Matrix Market reader
│   ├── symbolic/           # Slot tables, row words, pattern & schedule headers
│   └── bbdlu/              # Python orchestration (MPI transport, partitioning, CLI)
└── tests/                  # Unit and MPI integration tests
```

## Build

### Prerequisites
- C11 & C++17 compiler with OpenMP support (e.g., GCC / Clang)
- CMake >= 3.16
- CBLAS + LAPACKE library (OpenBLAS, Intel MKL, or AMD AOCL)
- Python >= 3.10 with `mpi4py` and an MPI implementation (MPICH / Open MPI)
- METIS shared library (`libmetis.so`, optional SuiteSparse `libamd.so`)

### Compile Native Kernels

```bash
# OpenBLAS backend (default)
cmake -S . -B build/blas \
  -DCMAKE_BUILD_TYPE=Release \
  -DBBD_USE_BLAS=ON \
  -DBBD_USE_OPENMP=ON \
  -DBBD_BLAS_NAME=openblas
cmake --build build/blas -j

# Intel MKL backend
cmake -S . -B build/mkl \
  -DCMAKE_BUILD_TYPE=Release \
  -DBBD_USE_BLAS=ON \
  -DBBD_USE_OPENMP=ON \
  -DBBD_BLAS_NAME=mkl_rt
cmake --build build/mkl -j

# Plain C/C++ fallback (no BLAS)
cmake -S . -B build/plain \
  -DCMAKE_BUILD_TYPE=Release \
  -DBBD_USE_BLAS=OFF \
  -DBBD_USE_OPENMP=ON
cmake --build build/plain -j
```

## Usage

Run with `mpiexec` and `--profile v0.2` (which activates persistent workspaces, supernode mode, `--intra-depth auto`, `--intra-schedule ready`, METIS `ufactor=100`, 32M panel staging, pivot retry, and GMRES-IR):

```bash
# 8 MPI ranks x 8 threads per rank (64 cores)
mpiexec -n 8 python3 bin/bbdlu path/to/matrix.mtx \
  --profile v0.2 \
  --depth 3 \
  --threads 8 \
  --blas-threads 1 \
  --no-btf
```

### Commonly Used Options

| Flag | Default / `v0.2` Profile | Description |
|---|---|---|
| `--profile {default,v0.1,v0.2}` | `default` | Recommended: `--profile v0.2` |
| `--depth D` | `2` | Upper MPI BBD tree depth (`2^D` leaf subtrees across MPI ranks) |
| `--threads T` | `1` | Worker threads per MPI rank |
| `--blas-threads B` | `1` | Internal BLAS thread count (keep `1` when using outer rank/thread parallelism) |
| `--intra-depth {auto,N}` | `auto` (`v0.2`) | Rank-local nested tree depth (`auto` adapts to matrix size & `--threads`) |
| `--comm-overlap {off,nonblocking,chunked}` | `off` | Enable `chunked` for streamed Schur overlap on multi-socket / multi-node runs |
| `--level-schedule {guided,flop-static,flop-lpt}` | `guided` | Same-level supernode scheduler (`flop-lpt` uses 3-stage FLOP static packing) |
| `--kernel PATH` | `auto` | Explicit path to `libbbdlu_blas.so` (e.g., `build/blas/libbbdlu_blas.so`) |
| `--metis-lib PATH` | auto-detect | Explicit path to `libmetis.so` if not in system library paths |
| `--no-btf` | BTF on | Skip outer Tarjan BTF scan when circuits form a single strongly connected block |
| `--numeric-repeats K` | `1` | Repeat numeric factorization/solve to measure steady-state reuse latency |

Example enabling chunked Schur communication overlap on 16 MPI ranks x 8 threads:

```bash
mpiexec -n 16 python3 bin/bbdlu path/to/matrix.mtx \
  --profile v0.2 \
  --depth 4 \
  --threads 8 \
  --blas-threads 1 \
  --no-btf \
  --comm-overlap chunked \
  --comm-chunks 4 \
  --comm-chunk-min-bytes 262144
```

## Testing

```bash
# Run unit & MPI tests
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# Optional: enable real-circuit terminal streaming test with a local SuiteSparse matrix
BBD_SANDIA_MATRIX=/path/to/Sandia-ASIC_320k.mtx \
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tests/test_comm_overlap.py -v
```
