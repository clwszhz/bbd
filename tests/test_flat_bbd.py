"""Flat separator/tree invariants, native/fallback parity, and explicit ancestry.

Run with the solver's Python: python3 -m unittest discover -s bbd/tests -v
"""

from array import array
import ctypes as ct
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bbdlu.csc import CsrGraph, view
from bbdlu.native_symbolic import NativeSymbolic
from bbdlu.order import Node, assign_owners, make_tree
from bbdlu.runtime import _should_apply_btf
from bbdlu.separator import flat_separator
from bbdlu.symbolic import ancestor_ids, count_cross_level_slots


LIBRARY = str(ROOT / "build/plain/libbbdlu.so")


def csr_graph(neighbors):
    offsets, indices = array("i", [0]), array("i")
    for adjacent in neighbors:
        indices.extend(sorted(adjacent))
        offsets.append(len(indices))
    return CsrGraph(offsets, indices, LIBRARY)


def tree(graph, depth, **kwargs):
    return make_tree(graph, depth, 1, 10_000, 1, None, 17, False,
                     lambda e: None, "spawn", flat_bbd=True, **kwargs)


class FlatBbdTests(unittest.TestCase):
    def check_groups(self, neighbors, groups, separator):
        blocks = [set(g) for g in [*groups, separator]]
        self.assertEqual(sum(map(len, blocks)), len(neighbors))
        self.assertEqual(set().union(*blocks), set(range(len(neighbors))))
        owner = {v: p for p, group in enumerate(groups) for v in group}
        for v, p in owner.items():
            self.assertTrue(all(w not in owner or owner[w] == p for w in neighbors[v]))

    def test_random_native_and_old_library_fallback(self):
        rng = random.Random(417)
        for n in (2, 5, 23, 97):
            for k in (2, 4, 8):
                for repeat in range(8):
                    neighbors = [set() for _ in range(n)]
                    for v in range(n):
                        for w in range(v):
                            if rng.random() < 0.13:
                                neighbors[v].add(w)
                                neighbors[w].add(v)
                    labels = [rng.randrange(k) for _ in range(n)]
                    # Nonidentity local-to-global order also tests deterministic tie breaking.
                    vertices = list(range(n))
                    rng.shuffle(vertices)
                    original = csr_graph(neighbors)
                    verts = array("i", vertices)
                    local_offsets, local_indices = original.induced(verts, return_arrays=True)
                    parts = (ct.c_int * n)(*(labels[v] for v in verts))
                    local_csr = view(local_offsets, ct.c_int), view(local_indices, ct.c_int)
                    native = flat_separator(verts, parts, original, k, local_csr)
                    with patch("bbdlu.separator.flat_separator_grouper", return_value=None):
                        fallback = flat_separator(verts, parts, original, k, local_csr)
                    self.assertEqual(native, fallback, (n, k, repeat))
                    self.check_groups(neighbors, *native[:2])

    def test_shared_endpoint_cover_is_compact(self):
        neighbors = [{1, 2, 3, 4}, {0}, {0}, {0}, {0}]
        interiors, selected, cut = flat_separator(tuple(range(5)), [0, 1, 2, 3, 1], neighbors, 4)
        self.assertEqual(selected, (0,))
        self.assertEqual(cut, 4)
        self.check_groups(neighbors, interiors, selected)

    def test_native_groups_preserve_audit_json_representation(self):
        import json
        graph = csr_graph([{1, 2}, {0}, {0}, set()])
        parts = (ct.c_int * 4)(0, 1, 2, 3)
        interiors, selected, cut = flat_separator(
            tuple(range(4)), parts, graph, 4,
            (view(graph.offsets, ct.c_int), view(graph.indices, ct.c_int)))
        self.assertIsInstance(selected, tuple)
        self.assertTrue(all(isinstance(group, tuple) for group in interiors))
        json.dumps({"interiors": interiors, "separator": selected, "cut_edges": cut})

    def test_star_64_children_postorder_and_owners(self):
        graph = csr_graph([set() for _ in range(192)])
        nodes, perm = tree(graph, 6)
        root = nodes[-1]
        self.assertEqual(root.children, tuple(range(2, 66)))
        self.assertEqual([n.id for n in nodes], [*range(2, 66), 1])
        self.assertEqual((root.id, root.depth, root.parent, len(root.block)), (1, 0, 0, 0))
        self.assertEqual(sorted(perm), list(range(192)))
        self.assertTrue(all(n.depth == 1 and n.parent == 1 and not n.children for n in nodes[:-1]))
        assign_owners(nodes, 64, list(range(64)), lambda e: None, allow_idle=True)
        self.assertEqual([n.owner for n in nodes[:-1]], list(range(64)))
        self.assertEqual(root.owner, 0)
        owners = list(reversed(range(64)))
        assign_owners(nodes, 64, owners, lambda e: None, allow_idle=True)
        self.assertEqual(root.owner, 63)

    def test_hubs_merge_into_only_root_separator(self):
        n = 2501
        graph = csr_graph([set(range(1, n)), *({0} for _ in range(1, n))])
        nodes, perm = tree(graph, 3)
        self.assertEqual(len(nodes), 9)
        self.assertEqual(list(nodes[-1].block), [0])
        self.assertEqual(sorted(perm), list(range(n)))
        self.check_groups(graph, [nd.block for nd in nodes[:-1]], nodes[-1].block)

    def test_degenerate_single_root_and_idle_ranks(self):
        graph = [set(range(5)) - {v} for v in range(5)]
        nodes, perm = tree(graph, 6)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(sorted(perm), list(range(5)))
        self.assertEqual((nodes[0].id, nodes[0].parent, nodes[0].children), (1, 0, ()))
        assign_owners(nodes, 4, list(range(4)), lambda e: None, allow_idle=True)
        self.assertEqual(nodes[0].owner, 0)
        with self.assertRaisesRegex(ValueError, "usable leaves"):
            assign_owners(nodes, 4, list(range(4)), lambda e: None)

    def test_depth_zero_preserves_serial_order(self):
        graph = [{1}, {0, 2}, {1, 3}, {2}]
        flat, p_flat = tree(graph, 0)
        nested, p_nested = make_tree(graph, 0, 1, 10_000, 1, None, 17, False,
                                     lambda e: None, "spawn")
        self.assertEqual(flat, nested)
        self.assertEqual(p_flat, p_nested)

    def test_explicit_ancestry_rejects_binary_id_false_positive(self):
        nodes = {1: Node(1, 0, (), (), (4, 8)),
                 4: Node(4, 1, (), (), (), 1), 8: Node(8, 1, (), (), (), 1)}
        self.assertEqual(tuple(ancestor_ids(nodes[8], nodes)), (1,))
        node = nodes[8]
        node.stop = 1
        blocks = array("i", [8, 4, 1])
        good = array("Q", [(2 << 32) | 2])
        bad = array("Q", [(1 << 32) | 1])
        native = NativeSymbolic(LIBRARY, "native")
        for backend in (None, native):
            self.assertEqual(count_cross_level_slots(node, good, blocks, (1,), backend), 0)
            with self.assertRaisesRegex(RuntimeError, "ancestors"):
                count_cross_level_slots(node, bad, blocks, (1,), backend)

    def test_invalid_partition_and_cut_count(self):
        graph = csr_graph([{1}, {0}])
        verts = array("i", [0, 1])
        csr = view(graph.offsets, ct.c_int), view(graph.indices, ct.c_int)
        with self.assertRaises(RuntimeError):
            flat_separator(verts, (ct.c_int * 2)(0, 4), graph, 4, csr)
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            flat_separator(verts, (ct.c_int * 2)(0, 1), graph, 2, csr, expected_cut=0)

    def test_btf_cannot_bypass_positive_depth_flat_tree(self):
        from types import SimpleNamespace
        args = SimpleNamespace(flat_bbd=True, depth=2, audit=False, pivoting="match",
                               numeric_repeats=1, btf_min_size=2048)
        btf = {"num_blocks": 2048, "max_block": 1, "large_blocks": 0}
        self.assertFalse(_should_apply_btf(btf, 2048, args))
        args.flat_bbd = False
        self.assertTrue(_should_apply_btf(btf, 2048, args))
        args.flat_bbd, args.depth = True, 0
        self.assertTrue(_should_apply_btf(btf, 2048, args))


if __name__ == "__main__":
    unittest.main()
