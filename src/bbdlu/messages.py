"""Message tags and transfers (with non-blocking Schur Isend) for one rank."""

from dataclasses import dataclass
from time import perf_counter as clock


PHASES = ("schur", "forward", "backward")


def message_tag(node, phase):
    return node * len(PHASES) + PHASES.index(phase)


@dataclass
class PendingSchur:
    buffer: object
    segments: tuple
    remaining: list
    ready: list


class RankMessages:
    def __init__(self, rank, transport, stats, trace, recv_buffers=None, overlap="off"):
        self.recv_buffers = recv_buffers
        self.rank = rank
        self.transport = transport
        self.stats = stats
        self.trace = trace
        self.local = {}
        self.posted_schur = {}
        self.pending_sends = []
        self.overlap = overlap != "off" and hasattr(transport, "post_recv_segments")
        self.receives = []
        self.outgoing = {}
        self.sent = {}
        stats.update(comm_overlap=overlap, schur_segments_sent=0, schur_early_segments_sent=0,
                     comm_first_segment_lead_s=0.)

    def post_schur(self, plans):
        for plan in plans:
            if self.overlap and plan.segments:
                self.outgoing[plan.node.id] = plan.segments
            for edge in plan.incoming:
                if edge.owner != self.rank:
                    args = (edge.owner, message_tag(edge.peer, "schur"), len(edge.schur_slots))
                    if self.overlap and edge.segments:
                        into = self.recv_buffers[edge.peer] if self.recv_buffers is not None else None
                        values, reqs = self.transport.post_recv_segments(*args, edge.segments, into)
                        state = PendingSchur(values, edge.segments, [0]*len(edge.segments), [])
                        self.posted_schur[edge.peer] = state
                        for req, i, expected, chunk in reqs:
                            state.remaining[i] += 1
                            self.receives.append((req, state, i, expected, chunk))
                        continue
                    self.posted_schur[edge.peer] = (
                        self.transport.post_recv(*args) if self.recv_buffers is None else
                        self.transport.post_recv(*args, into=self.recv_buffers[edge.peer]))

    def progress_schur(self, wait=False):
        if self.receives:
            fn = self.transport.wait_some if wait else self.transport.test_some
            completed = fn([item[0] for item in self.receives])
            for index, count in sorted(completed, reverse=True):
                _, state, segment, expected, chunk = self.receives.pop(index)
                if count != expected:
                    raise RuntimeError(f"Schur count mismatch: expected {expected}, got {count}")
                chunk.release()
                state.remaining[segment] -= 1
                if not state.remaining[segment]:
                    state.ready.append(segment)
        self.drain_sends()

    def take_ready_segments(self, node):
        state = self.posted_schur[node]
        ready, state.ready = state.ready, []
        return [state.segments[i] for i in sorted(ready)]

    def wait_for_dependency(self, node):
        state = self.posted_schur[node]
        while not state.ready and any(state.remaining):
            self.progress_schur(wait=True)

    def receive_child(self, edge, consume=None):
        node, peer = edge.peer, edge.owner
        state = self.posted_schur.get(node)
        if not isinstance(state, PendingSchur):
            return self.exchange("schur", False, node, peer, peer, self.rank, len(edge.schur_slots))
        began = clock()
        assembly = 0.
        self.progress_schur()
        while state.ready or any(state.remaining):
            self.wait_for_dependency(node)
            for seg in self.take_ready_segments(node):
                if consume:
                    start = clock()
                    consume(state.buffer, seg)
                    assembly += clock()-start
        del self.posted_schur[node]
        elapsed = clock()-began-assembly
        self.stats["factor_wait_s"] += elapsed
        self.trace(dict(event="transfer", phase="schur", operation="recv", node=node, sender=peer,
                        receiver=self.rank, bytes=8*len(state.buffer), owner_after_merge=self.rank, seconds=elapsed))
        return state.buffer

    def send_segment(self, node, peer, payload, seg, early=False):
        # Same source and tag, in wire order, including all physical fragments.
        view = memoryview(payload)[seg.first:seg.first+seg.count]
        reqs, chunks = self.transport.isend(peer, message_tag(node, "schur"), view)
        self.pending_sends.append((reqs, view, chunks))
        self.sent[node] = self.sent.get(node, 0)+1
        self.stats["schur_segments_sent"] += 1
        self.stats["schur_early_segments_sent"] += int(early)

    def finish_factor_epoch(self):
        self.drain_sends(wait=True)
        if self.receives or self.posted_schur or self.sent:
            raise RuntimeError("unconsumed Schur dependency at factor boundary")

    def drain_sends(self, wait=False):
        if not self.pending_sends:
            return
        if wait:
            began = clock()
            all_reqs = [req for reqs, _, _ in self.pending_sends for req in reqs]
            self.transport.wait_all(all_reqs)
            self.pending_sends.clear()
            self.stats["factor_send_s"] += clock() - began
            return
        remaining = []
        for item in self.pending_sends:
            reqs, _, _ = item
            if not self.transport.test_all(reqs):
                remaining.append(item)
        self.pending_sends = remaining

    def exchange(self, phase, sending, node, peer, source, target, payload):
        tag = message_tag(node, phase)
        if peer == self.rank:
            key = phase, node
            if sending:
                self.local[key] = payload
                return
            return self.local.pop(key)
        began = clock()
        if sending:
            size = len(payload) * payload.itemsize
            if phase == "schur" and hasattr(self.transport, "isend"):
                self.drain_sends(wait=False)
                if node in self.outgoing:
                    for seg in self.outgoing[node][self.sent.get(node, 0):]:
                        self.send_segment(node, peer, payload, seg)
                    self.sent.pop(node)
                else:
                    reqs, chunks = self.transport.isend(peer, tag, payload)
                    self.pending_sends.append((reqs, payload, chunks))
                    self.stats["schur_segments_sent"] += 1
            else:
                self.transport.send(peer, tag, payload)
        else:
            size = payload * 8
            if phase == "schur" and node in self.posted_schur:
                payload = self.transport.finish_recv(peer, tag, self.posted_schur.pop(node))
            else:
                payload = self.transport.recv(peer, tag, payload)
        elapsed = clock() - began
        if phase == "schur":
            self.stats["factor_send_s" if sending else "factor_wait_s"] += elapsed
            if sending:
                self.stats["schur_bytes_sent"] += size
        else:
            self.stats["solve_comm_s"] += elapsed
        self.trace({"event": "transfer", "phase": phase, "operation": "send" if sending else "recv",
                    "node": node, "sender": source, "receiver": target, "bytes": size,
                    "owner_after_merge": target if phase != "backward" else None, "seconds": elapsed})
        return payload

    def check_drained(self):
        self.drain_sends(wait=True)
        if self.local or self.posted_schur:
            raise RuntimeError(f"rank {self.rank}: local messages were left unconsumed")
