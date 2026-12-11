"""Select a budgeted handoff and attach a worker's rooted DAG to the coordinator DAG."""

from dataclasses import dataclass, replace
from typing import Iterable

from prototypes.dag import MemoryDAG, Node, _rank, memory_cost, node_cost, render_context


def _path_line(path):
    return "Path: " + " -> ".join(path) + "\n"


def _path_cost(path):
    return (len(_path_line(path).encode("utf-8")) + 3) // 4


@dataclass(frozen=True)
class PathHandoff:
    """Exactly the records and paths shown to the worker. Paths run source to dependent."""

    nodes: tuple[Node, ...]
    paths: tuple[tuple[str, ...], ...]

    @property
    def endpoints(self) -> tuple[str, ...]:
        if self.paths:
            return tuple(dict.fromkeys(path[-1] for path in self.paths))
        # A flat selection can also supply inputs to a worker invocation.
        return tuple(node.id for node in self.nodes)

    @property
    def text(self) -> str:
        return render_context(self.nodes) + "".join(map(_path_line, self.paths))

    @property
    def cost(self) -> int:
        return memory_cost(self.nodes) + sum(map(_path_cost, self.paths))


def flat_handoff(dag: MemoryDAG, query: str, budget: int) -> PathHandoff:
    """Use the existing BM25 policy with the same record serialization and no edges."""
    selected = dag.retrieve(query, budget, "flat")
    return PathHandoff(tuple(replace(node, parents=()) for node in selected), ())


def select_paths(dag: MemoryDAG, query: str, budget: int, max_hops: int = 2, *, packet_cost=None) -> PathHandoff:
    """Pack linked path segments ending at BM25 matches, then at recent records.

    For each endpoint, try one segment through each direct parent, preferring
    query-matching ancestors with recency as a tiebreaker. Try shorter segments
    when an earlier record would exceed the budget. A segment has at least one
    edge unless the endpoint is a graph root. Charge shared records once and
    charge each rendered path line. A caller with a different wire format can supply
    packet_cost(handoff) to measure the entire proposed packet, including fixed records.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("Memory budget must be a nonnegative integer")
    if type(max_hops) is not int or max_hops < 1:
        raise ValueError("max_hops must be a positive integer")
    matches = _rank(dag.nodes, query)
    scores = {dag.nodes[i].id: score for i, score in matches}
    position = {node.id: i for i, node in enumerate(dag.nodes)}
    costs = {node.id: node_cost(node) for node in dag.nodes}
    seeds = dict.fromkeys([*scores, *(node.id for node in reversed(dag.nodes))])
    seen = set()
    links = set()
    paths = []
    remaining = budget

    def materialize(chosen, edges, selected_paths):
        nodes = tuple(replace(n, parents=tuple(p for p in n.parents if (p, n.id) in edges))
                      for n in dag.nodes if n.id in chosen)
        return PathHandoff(nodes, tuple(selected_paths))

    def parents(node_id):
        return sorted(dag.by_id[node_id].parents,
                      key=lambda p: (scores.get(p, 0), position[p]), reverse=True)

    def candidates(path):
        if len(path) <= max_hops:
            for ancestor in parents(path[0]):
                yield from candidates((ancestor, *path))
        yield path

    def accept(path):
        nonlocal remaining
        extra = set(path) - seen
        edges = set(zip(path, path[1:]))
        if not extra and edges <= links:
            return True
        if packet_cost is None:
            charge = _path_cost(path) + sum(costs[node_id] for node_id in extra)
            if charge > remaining:
                return False
            remaining -= charge
        else:
            chosen = seen | extra
            packet = materialize(chosen, links | edges, (*paths, path))
            used = packet_cost(packet)
            if used > budget:
                return False
            remaining = budget - used
        paths.append(path)
        seen.update(extra)
        links.update(edges)
        return True

    for seed in seeds:
        if not remaining:
            break
        direct = parents(seed)
        if not direct:
            accept((seed,))
        for parent in direct:
            for path in candidates((parent, seed)):
                if accept(path):
                    break
    return materialize(seen, links, paths)


def merge_subgraph(dag: MemoryDAG, handoff: PathHandoff, worker_nodes: Iterable[Node]) -> MemoryDAG:
    """Attach an ordered worker DAG's sole entry to the endpoints in its supplied handoff.

    The worker DAG must use fresh IDs. Except for the source-to-entry links added
    here, every worker edge stays inside its own returned DAG.
    """
    delivered = set()
    for node in handoff.nodes:
        source = dag.by_id.get(node.id)
        if source is None or (node.kind, node.text) != (source.kind, source.text):
            raise ValueError(f"Handoff record {node.id!r} does not match coordinator memory")
        if node.id in delivered:
            raise ValueError(f"Duplicate handoff record {node.id!r}")
        delivered.add(node.id)
    if handoff.paths:
        if any(not path for path in handoff.paths):
            raise ValueError("Handoff contains an empty path")
        if {node_id for path in handoff.paths for node_id in path} != delivered:
            raise ValueError("Handoff paths must cover exactly the supplied records")
        for path in handoff.paths:
            if any(before not in dag.by_id[after].parents for before, after in zip(path, path[1:])):
                raise ValueError("Handoff path includes a missing dependency edge")
    # Validating the isolated worker graph also forbids cycles and direct links
    # into unrelated coordinator memory, even if the referenced ID exists there.
    worker = MemoryDAG(worker_nodes)
    if not worker.nodes or any(not node.parents for node in worker.nodes[1:]):
        raise ValueError("Worker DAG must have exactly one entry node")
    entry, *body = worker.nodes
    return MemoryDAG((*dag.nodes, replace(entry, parents=handoff.endpoints), *body))
