#!/usr/bin/env python3
"""Standalone M1 checks; writes only beneath this solver's build/m1-checks.

Run with build/toolchain/bin/python3 tests/milestone1_check.py.
Uses no third-party Python numerical packages.
"""
from array import array
from itertools import combinations
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bbdlu.cli import options
from bbdlu.csc import CsrGraph
from bbdlu.matrix import read_matrix, symmetric_graph
from bbdlu.metis import Metis, MetisTuning
from bbdlu.order import Node, assign_owners

LIB = ROOT / "build/blas/libbbdlu_blas.so"
OUT = ROOT / "build/m1-checks"
MATRICES = ROOT.parent / "matrices"


def csr(neighbors):
    offsets, edges = array("i", [0]), array("i")
    for adjacent in neighbors:
        edges.extend(sorted(adjacent))
        offsets.append(len(edges))
    return CsrGraph(offsets, edges, str(LIB))


def dense_counts(neighbors, order):
    # An SPD M-matrix avoids numerical cancellation of structural fill.
    n = len(order)
    lower = [[0.0] * n for _ in range(n)]
    for j in range(n):
        v = order[j]
        lower[j][j] = math.sqrt(1 + len(neighbors[v]) - sum(x*x for x in lower[j][:j]))
        for i in range(j + 1, n):
            a = -1.0 if order[i] in neighbors[v] else 0.0
            lower[i][j] = (a - sum(lower[i][k]*lower[j][k] for k in range(j))) / lower[j][j]
    return [sum(lower[i][j] != 0.0 for i in range(j, n)) for j in range(n)]


def check_counts():
    rng = random.Random(1741)
    graphs = []
    for name in ("grid5", "asym12"):
        n, entries = read_matrix(MATRICES / (name + ".mtx"))
        graphs.append((name, symmetric_graph(n, entries)))
    for trial in range(80):
        n = rng.randrange(1, 55)
        g = [set() for _ in range(n)]
        for i in range(n):
            for j in range(i):
                if rng.random() < 0.12:
                    g[i].add(j)
                    g[j].add(i)
        graphs.append((f"random-{trial}", g))
    for name, neighbors in graphs:
        graph = csr(neighbors)
        for mode in range(3):
            order = list(range(len(neighbors)))
            if mode == 1:
                order.reverse()
            elif mode == 2:
                rng.shuffle(order)
            parents = graph.elimination_parents(array("i", order))
            actual = list(graph.column_counts(order, parents))
            expected = dense_counts(neighbors, order)
            assert actual == expected, (name, mode, actual, expected)
    # Deep forest: verifies iterative postorder without Python/C recursion.
    n = 100_000
    graph = CsrGraph(array("i", [0]) * (n + 1), array("i"), str(LIB))
    assert set(graph.column_counts(range(n), [-1] * n)) == {1}
    offsets, edges = array("i", [0]), array("i")
    for vertex in range(n):
        if vertex:
            edges.append(vertex - 1)
        if vertex + 1 < n:
            edges.append(vertex + 1)
        offsets.append(len(edges))
    graph = CsrGraph(offsets, edges, str(LIB))
    counts = graph.column_counts(range(n), [*range(1, n), -1])
    assert counts[-1] == 1 and set(counts[:-1]) == {2}
    print("PASS column counts: grid5, asym12, 80 random graphs x 3 orders, 100k forest/chain", flush=True)


def check_owner_optimality():
    rng = random.Random(214)
    for count in range(1, 10):
        for ranks in range(1, count + 1):
            for _ in range(8):
                counts = [rng.randrange(0, 11) for _ in range(count)]
                leaves = [Node(100 + i, 4, (), (i,), (), 0, start=i, stop=i+1) for i in range(count)]
                assign_owners(leaves, ranks, list(range(ranks)), lambda e: None, policy="etree", counts=counts)
                assert {leaf.owner for leaf in leaves} == set(range(ranks))
                owners = [leaf.owner for leaf in leaves]
                assert owners == sorted(owners)
                work = [sum(counts[i]**2 for i, leaf in enumerate(leaves) if leaf.owner == rank)
                        for rank in range(ranks)]
                expected = min(max(sum(x*x for x in counts[a:b])
                                   for a, b in zip((0, *cuts), (*cuts, count)))
                               for cuts in combinations(range(1, count), ranks - 1))
                assert max(work) == expected, (counts, ranks, work, expected)
    print("PASS contiguous etree owner assignment: exact exhaustive min-max reference", flush=True)


def check_metis_options():
    path = ROOT / "build/toolchain/lib/libmetis.so"
    tuning = MetisTuning(metis_ufactor=50, metis_nseps=2, metis_ncuts=3, metis_niter=12,
                         metis_ctype="rm", metis_rtype="sep2sided", metis_iptype="edge", metis_no2hop=1,
                         nd_ufactor=80, nd_nseps=4, nd_ctype="shem", nd_rtype="sep1sided",
                         nd_compress=0, nd_ccorder=1, nd_pfactor=0)
    base = Metis(str(path), 32, 32)
    tuned = Metis(str(path), 32, 32, tuning=tuning)
    for kind in ("edge", "vertex", "kway", "nd"):
        before, after = base.options(17, kind), tuned.options(17, kind)
        assert after[18] == (80 if kind == "nd" else 50)
        assert after[17] == (4 if kind == "nd" else 2 if kind == "vertex" else before[17])
        assert after[8] == (3 if kind in ("edge", "kway") else before[8])
        assert after[7] == (before[7] if kind == "nd" else 12)
    for tol in ("0", "1.01", "nan", "-1"):
        result = subprocess.run([sys.executable, str(ROOT / "bin/bbdlu"), str(MATRICES / "grid5.mtx"),
                                 "--pivot-tol", tol], capture_output=True, text=True)
        assert result.returncode != 0 and "pivot-tol" in result.stderr
    print("PASS METIS option staging and pivot tolerance bounds", flush=True)


def mpi_case(name, matrix="Hamm-add32", flags=(), library=LIB):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / "build/toolchain/bin/mpiexec"), "-launcher", "fork", "-n", "4",
           sys.executable, str(ROOT / "bin/bbdlu"), str(MATRICES / (matrix + ".mtx")),
           "--kernel", str(library), "--log-dir", str(folder), "--solution", str(folder / "solution.txt"), *flags]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    (folder / "stdout.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (name, result.stdout[-1500:], result.stderr[-3000:])
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["passed"] and summary["relative_residual"] <= 1e-9
    print(f"PASS {name}: residual={summary['relative_residual']:.3g}", flush=True)
    return summary, (folder / "solution.txt").read_text()


def check_mpi():
    for matrix in ("asym5", "Hamm-add32"):
        persistent, x = mpi_case(matrix + "-persistent-10", matrix, ("--persistent", "--numeric-repeats", "10"))
        legacy, y = mpi_case(matrix + "-legacy-10", matrix, ("--no-persistent", "--numeric-repeats", "10"))
        assert persistent["persistent"] and not legacy["persistent"]
        assert x == y and persistent["relative_residual"] == legacy["relative_residual"]
        events = [json.loads(line) for line in (OUT / (matrix + "-persistent-10") / "rank-00.jsonl").read_text().splitlines()]
        assert len([e for e in events if e["event"] == "metrics"]) == 10
        assert len([e for e in events if e["event"] == "session_setup"]) == 1
    for policy in ("subtree", "etree", "equal", "vertices"):
        result, _ = mpi_case("owner-" + policy, flags=("--depth", "4", "--owner-policy", policy))
        assert result["owner_policy"] == policy
        if policy == "subtree":
            node_owners = {}
            for rank in range(4):
                for line in (OUT / "owner-subtree" / f"rank-{rank:02d}.jsonl").read_text().splitlines():
                    event = json.loads(line)
                    if event["event"] == "factor":
                        node_owners[event["node"]] = rank
                        if event["depth"] >= 2:
                            coarse = event["node"] >> (event["depth"] - 2)
                            assert rank == coarse - 4
            for node, owner in node_owners.items():
                if node < 4:
                    assert owner == node_owners[2*node]
    result, _ = mpi_case("metis-tuning", flags=("--metis-ufactor", "50", "--metis-nseps", "2"))
    assert result["metis_tuning"] == {"metis_ufactor": 50, "metis_nseps": 2}
    mpi_case("nd-tuning", flags=("--amd-max-size", "0", "--nd-ufactor", "50", "--nd-nseps", "2",
                                "--nd-ctype", "rm", "--nd-rtype", "sep2sided", "--nd-compress", "0",
                                "--nd-ccorder", "1", "--nd-pfactor", "0"))
    for backend in ("blas", "aocl"):
        mpi_case(backend + "-supernode-persistent", flags=("--mode", "supernode", "--threads", "2",
                                                         "--numeric-repeats", "3", "--refinement-steps", "2"),
                 library=ROOT / f"build/{backend}/libbbdlu_blas.so")
    mpi_case("central-etree", flags=("--no-distributed-symbolic", "--depth", "4", "--owner-policy", "etree"))
    mpi_case("central-subtree", flags=("--no-distributed-symbolic", "--depth", "4", "--owner-policy", "subtree"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    check_counts()
    check_owner_optimality()
    check_metis_options()
    check_mpi()
    print("Milestone 1 standalone verification: ALL PASS", flush=True)
