"""Assign physical CPU cores and compute single-host dynamic core reclamation."""

import os
from pathlib import Path

from .matching import maximum_matching


def cpu_numa_node(cpu):
    """Return the NUMA node index for `cpu`, or 0 if unavailable."""
    cpu_dir = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    if cpu_dir.is_dir():
        for entry in cpu_dir.iterdir():
            name = entry.name
            if name.startswith("node") and name[4:].isdigit():
                return int(name[4:])
    return 0


def affinity_plan(size, args, masks=None):
    if args.bind == "inherited":
        return None
    visible = sorted(set.union(*map(set, masks)) if masks is not None else os.sched_getaffinity(0))
    by_core = {}
    core_of = {}
    for cpu in visible:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = topology.read_text().strip() if topology.is_file() else str(cpu)
        by_core.setdefault(key, cpu)
        core_of[cpu] = key
    physical = sorted(by_core.values())
    per_rank = args.threads * args.blas_threads
    if masks is not None and any(mask != masks[0] for mask in masks):
        choices = []
        for mask in masks:
            cores = {}
            for cpu in sorted(mask):
                cores.setdefault(core_of[cpu], cpu)
            choices.append(cores)
        adjacency = {r * per_rank + i: choices[r] for r in range(size) for i in range(per_rank)}
        assignment, _ = maximum_matching(adjacency)
        if len(assignment) != size * per_rank:
            choices = [{cpu: cpu for cpu in sorted(mask)} for mask in masks]
            adjacency = {r * per_rank + i: choices[r] for r in range(size) for i in range(per_rank)}
            assignment, _ = maximum_matching(adjacency)
        if len(assignment) != size * per_rank:
            raise ValueError("rank CPU masks cannot provide the requested threads; adjust launcher binding")
        return [[choices[r][assignment[r * per_rank + i]] for i in range(per_rank)] for r in range(size)]
    cores = physical if len(physical) >= size * per_rank else visible
    if len(cores) < size * per_rank:
        raise ValueError("insufficient allowed CPUs for --bind auto; use fewer threads or --bind inherited")
    return [cores[i * per_rank:(i + 1) * per_rank] for i in range(size)]


def compute_reclaim_plan(node_meta, rank, base_cpus, host_cpus_by_rank):
    """Compute guaranteed-disjoint reclaimed CPU sets for each node owned by `rank`.

    `node_meta` is a list of `(node_id, parent_id, owner)` tuples for the full BBD tree.
    A rank `q != rank` is guaranteed retired before factoring node `N` iff EVERY node
    owned by `q` is a strict descendant of `N` in the BBD tree. Because strict descendant
    subtrees of concurrently active nodes are pairwise disjoint, reclaimed CPU sets are
    mathematically guaranteed non-overlapping across active ranks.
    """
    if not host_cpus_by_rank or len(host_cpus_by_rank) <= 1 or not base_cpus:
        return {}
    parent_of = {nid: pid for nid, pid, _ in node_meta}
    nodes_by_owner = {}
    for nid, _, owner in node_meta:
        nodes_by_owner.setdefault(owner, []).append(nid)

    def is_strict_descendant(desc, anc):
        cur = parent_of.get(desc, 0)
        while cur:
            if cur == anc:
                return True
            cur = parent_of.get(cur, 0)
        return False

    base_set = set(base_cpus)
    base_numa = cpu_numa_node(base_cpus[0])
    reclaim = {}
    for nid, _, owner in node_meta:
        if owner != rank:
            continue
        cpus = set(base_set)
        for peer, peer_cpus in host_cpus_by_rank.items():
            if peer == rank or not peer_cpus:
                continue
            peer_nodes = nodes_by_owner.get(peer, ())
            if peer_nodes and all(is_strict_descendant(pn, nid) for pn in peer_nodes):
                cpus.update(peer_cpus)
        if len(cpus) > len(base_set):
            # Prefer same-NUMA-socket cores first so moderate thread caps stay NUMA-local.
            ordered = sorted(cpus, key=lambda c: (0 if cpu_numa_node(c) == base_numa else 1, c))
            reclaim[nid] = ordered
    return reclaim
