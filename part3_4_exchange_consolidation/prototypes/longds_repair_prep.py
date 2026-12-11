"""Memory views for verified repairs."""
from prototypes.dag import MemoryDAG


QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


ARMS = ("full", "shortened", "shortened_lesson")


def included_nodes(prefix, private_detour):
    """Hide only verified candidates that no surviving event needs, even transitively.

    Caller supplies the observed prefix and previously verified private event IDs.
    Edges describe data/state dependencies. The reason an agent tried a correction
    stays in the audit trail even when the old error supplies no required data.
    """
    graph = MemoryDAG(prefix)
    hidden = set(private_detour)
    if not hidden <= graph.by_id.keys():
        raise ValueError("A detour event is outside the current prefix")
    for node in reversed(graph.nodes):
        if node.id not in hidden:
            hidden.difference_update(node.parents)
    return MemoryDAG(n for n in graph.nodes if n.id not in hidden).nodes
