"""Command-line options and the public solver entry point."""

from argparse import ArgumentParser
import ctypes as ct
from ctypes.util import find_library
import math
import os
from pathlib import Path
import sys

from .runtime import run


BLAS_CONTROLS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "GOTO_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def options(argv):
    parser = ArgumentParser(description="Nested edge-cut BBD sparse LU")
    parser.add_argument("--profile", choices=("default", "v0.1", "v0.2"), default="default")
    parser.add_argument("matrix", type=Path, help="real Matrix Market matrix or circuit capture .csc.bin")
    parser.add_argument("--rhs", type=Path, help="optional RHS with n whitespace-separated values")
    parser.add_argument("--solution", type=Path, help="write original-order solution, one value per line")
    parser.add_argument("--transport", choices=("mpi", "pipe"), default="mpi")
    parser.add_argument("--ranks", type=int, default=1, help="only for pipe transport")
    parser.add_argument("--depth", type=int, default=2, help="upper BBD depth")
    parser.add_argument("--flat-bbd", action="store_true",
                        help="use single-level flat k-way BBD instead of recursive binary nested BBD")
    parser.add_argument("--intra-depth", default="0", help="additional rank-local tree depth: auto or nonnegative integer")
    parser.add_argument("--comm-overlap", choices=("off", "nonblocking", "chunked"), default="off",
                        help="off retains baseline asynchronous Schur transfers")
    parser.add_argument("--comm-chunks", type=int, default=4)
    parser.add_argument("--comm-chunk-min-bytes", type=int, default=1048576)
    parser.add_argument("--level-schedule", choices=("guided", "flop-static", "flop-lpt"), default="guided")
    parser.add_argument("--intra-schedule", choices=("serial", "levels", "ready"), default=None)
    parser.add_argument("--intra-phases", default="symbolic,numeric,solve")
    parser.add_argument("--intra-hybrid-threads", action="store_true")
    updates = parser.add_mutually_exclusive_group()
    updates.add_argument("--precompute-updates", dest="precompute_updates", action="store_true", default=True)
    updates.add_argument("--no-precompute-updates", dest="precompute_updates", action="store_false")
    parser.add_argument("--min-child", type=int, default=1)
    parser.add_argument("--local-nd-min", type=int, default=3, help="minimum local block size for ND")
    parser.add_argument("--local-nd-depth", type=int, default=0,
                        help="maximum explicit local METIS separator levels before the NodeND fallback")
    parser.add_argument("--amd-max-size", type=int, default=64, help="use AMD for small local blocks; 0 disables it")
    parser.add_argument("--amd-lib", help="optional SuiteSparse AMD shared library")
    parser.add_argument("--preprocess-workers", type=int,
                        help="worker count for independent regions; scales automatically for large inputs")
    parser.add_argument("--partition", choices=("metis", "bfs"), default="metis")
    parser.add_argument("--separator-method", choices=("edge-cover", "metis-vertex"), default=None,
                        help="defaults to metis-vertex for METIS and edge-cover for BFS")
    parser.add_argument("--metis-lib")
    parser.add_argument("--metis-idx-width", type=int, choices=(32, 64), default=32)
    parser.add_argument("--metis-real-width", type=int, choices=(32, 64), default=32)
    parser.add_argument("--metis-ufactor", type=int, default=None)
    parser.add_argument("--metis-nseps", type=int, default=None)
    parser.add_argument("--metis-ncuts", type=int, default=None)
    parser.add_argument("--metis-niter", type=int, default=None)
    parser.add_argument("--metis-ctype", choices=("shem", "rm"), default=None)
    parser.add_argument("--metis-rtype", choices=("sep1sided", "sep2sided"), default=None)
    parser.add_argument("--metis-iptype", choices=("edge", "node"), default=None)
    parser.add_argument("--metis-no2hop", type=int, choices=(0, 1), default=None)
    parser.add_argument("--nd-ufactor", type=int, default=None)
    parser.add_argument("--nd-nseps", type=int, default=None)
    parser.add_argument("--nd-ctype", choices=("shem", "rm"), default=None)
    parser.add_argument("--nd-rtype", choices=("sep1sided", "sep2sided"), default=None)
    parser.add_argument("--nd-compress", type=int, choices=(0, 1), default=None)
    parser.add_argument("--nd-ccorder", type=int, choices=(0, 1), default=None)
    parser.add_argument("--nd-pfactor", type=int, default=None)
    parser.add_argument("--owner-policy", choices=("legacy", "equal", "vertices", "etree", "subtree"), default="legacy")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--owner-order", help="comma-separated permutation of ranks in leaf order")
    parser.add_argument("--mode", choices=("column", "supernode"), default="column")
    parser.add_argument("--super-width", type=int, default=8)
    parser.add_argument("--super-extra", type=float, default=0.20)
    parser.add_argument("--dense-root-width", type=int, default=None,
                        help="width limit for dense root LAPACK/BLAS path (default 4096 in BLAS supernode mode)")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--row-major-fill", action="store_true",
                        help="store native numeric fill slots consecutively by row")
    layout.add_argument("--row-major-values", action="store_true", default=None,
                        help="store original entries, child contributions and fill slots by row (default ON)")
    layout.add_argument("--no-row-major-values", dest="row_major_values", action="store_false",
                        help="disable default row-major value slot layout")
    parser.add_argument("--max-panel-entries", type=int, default=4_000_000,
                        help="logical Schur entries per grouped task; packed scalar updates can exceed it")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--kernel", default="auto", help="auto, python, or absolute/relative library path")
    parser.add_argument("--symbolic-backend", choices=("auto", "python", "native"), default="auto")
    parser.add_argument("--bind", choices=("auto", "inherited"), default="auto")
    parser.add_argument("--pivot-floor", type=float, default=1e-14, help="absolute rejection threshold")
    parser.add_argument("--pivot-tol", type=float, default=1e-3,
                        help="relative threshold pivoting tolerance inside supernodes/columns (default 1e-3)")
    parser.add_argument("--pivot-policy", choices=("fixed", "retry"), default="fixed")
    parser.add_argument("--pivot-retry-tols", default="0.1,1.0")
    persistent = parser.add_mutually_exclusive_group()
    persistent.add_argument("--persistent", dest="persistent", action="store_true", default=True)
    persistent.add_argument("--no-persistent", dest="persistent", action="store_false")
    parser.add_argument("--mc64-diag-tol", type=float, default=1e-3,
                        help="trigger C++ MC64 weighted matching when any diagonal < tol * max entry")
    parser.add_argument("--pivoting", choices=("match", "static"), default="match",
                        help="match weak diagonals before partitioning and allow native row swaps within a region (match)")
    parser.add_argument("--btf", dest="btf", action="store_true", default=True,
                        help="enable Tarjan SCC Block Triangular Form preprocessing (default ON)")
    parser.add_argument("--no-btf", dest="btf", action="store_false",
                        help="disable BTF preprocessing")
    parser.add_argument("--btf-min-size", type=int, default=2048,
                        help="minimum matrix dimension to apply outer BTF block reduction (default 2048)")
    parser.add_argument("--hub-peel", dest="hub_peel", action="store_true", default=True,
                        help="peel ultra-dense global hubs directly into root separator (default ON)")
    parser.add_argument("--no-hub-peel", dest="hub_peel", action="store_false",
                        help="disable ultra-dense global hub peeling")
    parser.add_argument("--reclaim-cores", dest="reclaim_cores", action="store_true", default=True,
                        help="dynamically reclaim retired same-host rank cores at upper/root levels (default ON)")
    parser.add_argument("--no-reclaim-cores", dest="reclaim_cores", action="store_false",
                        help="disable single-host dynamic core reclamation")
    parser.add_argument("--distributed-symbolic", dest="distributed_symbolic", action="store_true", default=True,
                        help="distribute leaf ordering and bottom-up symbolic analysis across MPI ranks (default ON)")
    parser.add_argument("--no-distributed-symbolic", dest="distributed_symbolic", action="store_false",
                        help="run centralized rank-0 symbolic analysis")
    parser.add_argument("--residual-limit", type=float, default=1e-9, help="relative residual failure threshold")
    parser.add_argument("--refinement-steps", type=int, default=0,
                        help="maximum residual-correction solves using the original MPI factors")
    parser.add_argument("--gmres-ir-steps", type=int, default=5,
                        help="maximum right-preconditioned GMRES fallback steps; 0 disables it")
    parser.add_argument("--numeric-repeats", type=int, default=1,
                        help="repeat numeric factor/solve; omit the first repetition from timings")
    parser.add_argument("--log-dir", type=Path, help="directory for preprocessing, per-rank logs and result")
    parser.add_argument("--audit", action="store_true", help="record small matrices and verify each Schur update")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    # Track destinations, including aliases/negative forms and --flag=value.
    option_tokens = argv[:argv.index("--")] if "--" in argv else argv
    explicit = set()
    for token in option_tokens:
        flag = token.split("=", 1)[0]
        if flag.startswith("--"):
            actions = parser._option_string_actions
            matches = [actions[flag]] if flag in actions else [
                action for name, action in actions.items() if name.startswith(flag)]
            explicit.update(action.dest for action in matches)
    args.profile_super_width = args.profile in ("v0.1", "v0.2") and "super_width" not in explicit
    if args.profile in ("v0.1", "v0.2"):
        preset = dict(persistent=True, mode="supernode", intra_depth="auto",
                      intra_schedule="ready", metis_ufactor=100, max_panel_entries=32_000_000,
                      pivot_policy="retry", pivot_retry_tols="0.1,1.0", gmres_ir_steps=5,
                      refinement_steps=10)
        for name, value in preset.items():
            if name not in explicit:
                setattr(args, name, value)

    args.mpi_depth = args.depth
    try:
        args.intra_depth = "auto" if args.intra_depth == "auto" else int(args.intra_depth)
        if args.intra_depth != "auto" and args.intra_depth < 0:
            raise ValueError()
    except ValueError:
        parser.error("--intra-depth must be auto or an integer >= 0")
    if args.flat_bbd and args.intra_depth not in (0, "auto"):
        parser.error("--intra-depth requires recursive nested BBD")
    phases = args.intra_phases.split(",") if args.intra_phases else []
    if len(set(phases)) != len(phases) or set(phases) - {"symbolic", "numeric", "solve"}:
        parser.error("--intra-phases must be a comma-separated subset of symbolic,numeric,solve")
    args.intra_phases = tuple(phases)
    if args.intra_depth != "auto" and args.depth + args.intra_depth > 16:
        parser.error("effective tree depth must be <= 16")
    if args.separator_method is None:
        args.separator_method = "metis-vertex" if args.partition == "metis" else "edge-cover"
    if not 0 <= args.depth <= 16:
        parser.error("--depth must be between 0 and 16")
    if not 0 <= args.local_nd_depth <= 24 or (args.local_nd_depth and args.partition != "metis"):
        parser.error("--local-nd-depth requires METIS and must be between 0 and 24")
    if args.amd_max_size < 0:
        parser.error("--amd-max-size must be nonnegative")
    for name in ("min_child", "local_nd_min", "super_width",
                 "max_panel_entries", "threads", "blas_threads", "ranks", "numeric_repeats"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.comm_chunks < 1 or args.comm_chunk_min_bytes < 0:
        parser.error("--comm-chunks must be positive and --comm-chunk-min-bytes nonnegative")
    if args.preprocess_workers is not None and args.preprocess_workers < 1:
        parser.error("--preprocess-workers must be positive")
    if args.pivot_policy == "retry" and args.transport != "mpi":
        parser.error("--pivot-policy retry requires MPI")
    if args.refinement_steps < 0 or (args.refinement_steps and args.transport != "mpi"):
        parser.error("--refinement-steps requires MPI and a nonnegative step count")
    if args.gmres_ir_steps < 0:
        parser.error("--gmres-ir-steps must be nonnegative")
    if args.numeric_repeats > 1 and args.transport != "mpi":
        parser.error("--numeric-repeats requires MPI")
    if args.numeric_repeats > 1 and args.audit:
        parser.error("use one numeric repetition for a per-node audit")
    if args.transport == "mpi" and args.ranks != 1:
        parser.error("with MPI, set the rank count in mpiexec")
    for name in ("super_extra", "pivot_floor", "pivot_tol", "mc64_diag_tol", "residual_limit"):
        value = getattr(args, name)
        if value < 0 or not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not 0.0 < args.pivot_tol <= 1.0:
        parser.error("--pivot-tol must satisfy 0 < tolerance <= 1")
    try:
        retry_tols = [float(value) for value in args.pivot_retry_tols.split(",")]
    except ValueError:
        parser.error("--pivot-retry-tols must be comma-separated tolerances")
    if not retry_tols or any(not math.isfinite(tol) or not 0.0 < tol <= 1.0 for tol in retry_tols):
        parser.error("--pivot-retry-tols must contain tolerances in (0, 1]")
    if retry_tols != sorted(set(retry_tols)):
        parser.error("--pivot-retry-tols must be strictly increasing")
    for name in ("metis_ufactor", "metis_nseps", "metis_ncuts", "metis_niter", "nd_ufactor", "nd_nseps", "nd_pfactor"):
        value = getattr(args, name)
        if value is not None and value < (0 if name == "nd_pfactor" else 1):
            parser.error(f"--{name.replace('_', '-')} is below its minimum")
    if args.audit and args.log_dir is None:
        parser.error("--audit requires --log-dir")
    if args.partition != "metis" and args.separator_method == "metis-vertex":
        parser.error("--separator-method metis-vertex requires --partition metis")

    root = Path(__file__).resolve().parents[2]
    if args.partition == "metis" and not args.metis_lib:
        bundled_metis = root / "build/toolchain/lib/libmetis.so"
        if bundled_metis.is_file():
            args.metis_lib = str(bundled_metis)
    if args.amd_max_size and args.partition == "metis" and not args.amd_lib:
        bundled_amd = root / "build/klu-env/lib/libamd.so"
        args.amd_lib = find_library("amd") or (str(bundled_amd) if bundled_amd.is_file() else None)
    if args.kernel == "auto":
        build = root / "build"
        candidates = (
            build / "blas/libbbdlu_blas.so",
            build / "native-indexed/libbbdlu_blas.so",
            build / "native-release/libbbdlu_blas.so",
            build / "libbbdlu_blas.so",
            build / "plain/libbbdlu.so",
            build / "plain-indexed/libbbdlu.so",
            build / "plain-release/libbbdlu.so",
            build / "libbbdlu.so",
        )
        args.kernel_library = next((str(path) for path in candidates if path.is_file()), None)
    else:
        args.kernel_library = None if args.kernel == "python" else str(Path(args.kernel).resolve())

    # Resolve smart layout & dense-root defaults once the kernel library is known.
    if args.row_major_values is None:
        args.row_major_values = (
            not args.row_major_fill
            and args.kernel_library is not None
            and args.symbolic_backend != "python"
        )
    if args.dense_root_width is None:
        use_dense = False
        if args.mode == "supernode" and args.kernel_library is not None and args.symbolic_backend != "python":
            try:
                lib = ct.CDLL(args.kernel_library)
                lib.bbd_blas_enabled.restype = ct.c_int
                use_dense = bool(lib.bbd_blas_enabled())
            except OSError:
                use_dense = False
        args.dense_root_width = 4096 if use_dense else 0
    if not 0 <= args.dense_root_width <= 16384 or (args.dense_root_width and args.mode != "supernode"):
        parser.error("--dense-root-width requires supernode mode and a width between 0 and 16384")
    return args


def main(argv=None):
    args = options(argv)
    for name in BLAS_CONTROLS:
        os.environ[name] = str(args.blas_threads)
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ.setdefault("GOMP_SPINCOUNT", "10000")
    if not args.reclaim_cores:
        os.environ["OMP_NUM_THREADS"] = str(max(args.threads, args.blas_threads))
    else:
        # Leave OMP_NUM_THREADS uncapped for reclaimed cores while explicit num_threads() bounds workers.
        os.environ.pop("OMP_NUM_THREADS", None)
    try:
        return run(args)
    except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError, MemoryError) as error:
        print(f"bbdlu: {error}", file=sys.stderr)
        return 1
