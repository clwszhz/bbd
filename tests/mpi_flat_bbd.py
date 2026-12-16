"""Run flat BBD MPI regressions using the existing local SuiteSparse fixtures."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from bbdlu.matrix import exact_problem, read_matrix, write_matrix


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="run only the named case (repeatable)")
    parser.add_argument("--launcher", default=str(WORKSPACE / "build/toolchain/bin/mpiexec") + " -launcher fork")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matrices = WORKSPACE / "matrices"
    captures = WORKSPACE / "build/preprocess-suite-compact"
    add20, asym5 = matrices / "Hamm-add20.mtx", matrices / "asym5.mtx"
    memplus, rajat = captures / "Hamm-memplus.csc.bin", captures / "Rajat-rajat15.csc.bin"
    diagonal, clique = args.out / "diagonal2048.mtx", args.out / "clique5.mtx"
    dense_border = args.out / "dense-border512.mtx"
    asym5_capture = args.out / "asym5.csc.bin"
    n, entries = read_matrix(asym5)
    offsets, rows, values = [0], [], []
    for col in range(n):
        for row in range(n):
            if (row, col) in entries:
                rows.append(row)
                values.append(entries[row, col])
        offsets.append(len(rows))
    _, rhs = exact_problem(n, entries)
    asym5_capture.write_bytes(struct.pack(
        f"<QQ{len(offsets) + len(rows)}i{len(values) + len(rhs)}d",
        n, len(values), *offsets, *rows, *values, *rhs))
    write_matrix(diagonal, 2048, {(i, i): float(i + 1) for i in range(2048)})
    write_matrix(clique, 5, {(i, j): 10.0 if i == j else 0.1 for i in range(5) for j in range(5)})
    entries = {(i, j): 10.0 if i == j else 0.001 for i in range(256) for j in range(256)}
    entries.update({(i, i): 10.0 for i in range(256, 512)})
    entries.update({(i, i + 256): -0.02 for i in range(256)})
    entries.update({(i + 256, i): 0.03 for i in range(256)})
    write_matrix(dense_border, 512, entries)
    cases = [
        ("asym5-4-audit", asym5, 4, 2, "column", ["--audit"]),
        ("add20-4", add20, 4, 2, "column", []),
        ("add20-8", add20, 8, 3, "column", []),
        ("memplus-8", memplus, 8, 3, "supernode", []),
        ("memplus-16", memplus, 16, 4, "supernode", []),
        ("rajat15-16", rajat, 16, 4, "supernode", []),
        ("add20-2", add20, 2, 1, "column", []),
        ("add20-32", add20, 32, 5, "column", []),
        ("add20-64", add20, 64, 6, "column", []),
        ("asym5-bfs-audit-super", asym5, 4, 2, "supernode", ["--partition", "bfs", "--audit"]),
        ("asym5-python-column", asym5, 4, 2, "column", ["--kernel", "python", "--audit"]),
        ("asym5-python-super", asym5, 4, 2, "supernode", ["--kernel", "python", "--audit"]),
        ("add20-central-column", add20, 8, 3, "column",
         ["--no-distributed-symbolic", "--preprocess-workers", "2"]),
        ("memplus-central-super", memplus, 8, 3, "supernode", ["--no-distributed-symbolic"]),
        ("memplus-sparse-root", memplus, 8, 3, "supernode", ["--dense-root-width", "0"]),
        ("asym5-plain-audit", asym5, 4, 2, "column",
         ["--kernel", str(ROOT / "build/plain/libbbdlu.so"), "--audit"]),
        ("asym5-aocl-audit", asym5, 4, 2, "supernode",
         ["--kernel", str(ROOT / "build/aocl/libbbdlu_blas.so"), "--audit"]),
        ("asym5-distributed-bfs", asym5, 4, 2, "column", ["--partition", "bfs"]),
        ("clique-single-root-idle", clique, 4, 2, "supernode", ["--audit"]),
        ("clique-distributed-idle", clique, 4, 2, "column", []),
        ("asym5-owner-order", asym5, 4, 2, "supernode", ["--owner-order", "2,0,3,1", "--audit"]),
        ("asym5-zero-depth", asym5, 1, 0, "column", ["--audit"]),
        ("diagonal-btf-flat", diagonal, 4, 2, "column", []),
        ("dense-root-distributed", dense_border, 16, 4, "supernode", []),
        ("dense-root-central", dense_border, 16, 4, "supernode", ["--no-distributed-symbolic"]),
        ("asym5-captured-audit-column", asym5_capture, 4, 2, "column", ["--audit"]),
        ("asym5-captured-audit-super", asym5_capture, 4, 2, "supernode", ["--audit"]),
    ]
    if args.case:
        unknown = set(args.case) - {case[0] for case in cases}
        if unknown:
            parser.error(f"unknown cases: {sorted(unknown)}")
        cases = [case for case in cases if case[0] in args.case]
    results = []
    for label, matrix, ranks, depth, mode, extra in cases:
        folder = args.out / label
        cmd = [*shlex.split(args.launcher), "-n", str(ranks), sys.executable, str(ROOT / "bin/bbdlu"),
               str(matrix), "--depth", str(depth), "--flat-bbd", "--mode", mode,
               "--log-dir", str(folder), *extra]
        started = time.monotonic()
        with (args.out / (label + ".console.log")).open("w") as console:
            console.write(shlex.join(cmd) + "\n")
            console.flush()
            done = subprocess.run(cmd, stdout=console, stderr=subprocess.STDOUT, timeout=240)
        if done.returncode:
            raise AssertionError(f"{label} exited {done.returncode}; see {console.name}")
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["passed"] and summary["flat_bbd"], label
        assert summary["relative_residual"] <= 1e-12, label
        assert 1 <= summary["leaves"] <= 2 ** depth and not summary["btf_applied"], label
        factors = {}
        for log in folder.glob("rank-*.jsonl"):
            for line in log.read_text().splitlines():
                event = json.loads(line)
                if event["event"] == "factor":
                    assert event["node"] not in factors, label
                    factors[event["node"]] = event
        root = factors[1]
        assert root["depth"] == 0, label
        if len(factors) > 1:
            children = list(range(2, summary["leaves"] + 2))
            assert root["children"] == children, label
            assert set(factors) == {1, *children}, label
            assert all(factors[c]["depth"] == 1 and not factors[c]["children"] for c in children), label
            assert root["rank"] == factors[children[0]]["rank"], label
        else:
            assert summary["leaves"] == 1 and root["children"] == [], label
        if label.startswith(("add20-", "memplus-", "rajat15-")):
            assert summary["leaves"] == 2 ** depth, label
        if label == "clique-single-root-idle" or label == "clique-distributed-idle":
            assert summary["leaves"] == 1 and summary["root_n"] == 5, label
        if label.startswith("dense-root-"):
            assert summary["root_n"] >= 192, label
            assert root["dense_root"], label
            if label == "dense-root-central":
                symbols = [json.loads(line) for line in (folder / "preprocess.jsonl").read_text().splitlines()]
                root_symbol = next(e for e in symbols if e["event"] == "symbolic" and e["node"] == 1)
                assert root_symbol["level_count"] == 1, label
        record = {"case": label, "rc": done.returncode, "wall_s": time.monotonic() - started}
        record.update({key: summary[key] for key in (
            "ranks", "mode", "passed", "flat_bbd", "distributed_symbolic", "leaves", "root_n",
            "relative_residual", "preprocess_s", "factor_wall_s", "solve_wall_s", "btf_applied")})
        results.append(record)
        result_file = "mpi-selected-results.json" if args.case else "mpi-results.json"
        (args.out / result_file).write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
