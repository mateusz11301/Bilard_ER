from __future__ import annotations

from dataclasses import dataclass

from bilard_er.db.repository import ordered_pair


@dataclass(frozen=True)
class PositiveEdge:
    uid_a: str
    uid_b: str
    weight: float
    method: str  # 'human_approved' | 'auto_ml' | 'tournament_bridge'


@dataclass
class ClusteringResult:
    clusters: list[set[str]]
    blocked_merges: list[tuple[str, str, float, str]]  # (uid_a, uid_b, weight, reason)


def constrained_graph_clustering(
    nodes: list[str],
    positive_edges: list[PositiveEdge],
    cannot_link_pairs: dict[tuple[str, str], str],
) -> ClusteringResult:
    """
    Greedy Constrained Graph Clustering (Conflict-Safe Union-Find):
      - Processes edges in descending priority (human MUST_LINK first, then highest match probability).
      - Before merging cluster C1 and cluster C2, verifies that NO pair (u in C1, v in C2)
        violates ANY CANNOT_LINK constraint.
      - Prevents the classic transitive-bridging bug where A≈B and B≈C merges homonyms A and C!
    """
    parent: dict[str, str] = {n: n for n in nodes}
    members: dict[str, set[str]] = {n: {n} for n in nodes}

    # Build fast adjacency list for CANNOT_LINK checks
    cl_adj: dict[str, dict[str, str]] = {}
    for (u, v), reason in cannot_link_pairs.items():
        cl_adj.setdefault(u, {})[v] = reason
        cl_adj.setdefault(v, {})[u] = reason

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def cluster_conflict(root_a: str, root_b: str) -> str | None:
        set_a = members[root_a]
        set_b = members[root_b]
        # Iterate over the smaller set for speed
        small, large = (set_a, set_b) if len(set_a) <= len(set_b) else (set_b, set_a)
        for u in small:
            forbidden = cl_adj.get(u)
            if not forbidden:
                continue
            for v in large:
                if v in forbidden:
                    return forbidden[v]
        return None

    # Sort: human MUST_LINK first, then highest probability
    sorted_edges = sorted(
        positive_edges,
        key=lambda e: (1 if e.method == "human_approved" else 0, e.weight),
        reverse=True,
    )

    blocked: list[tuple[str, str, float, str]] = []
    for edge in sorted_edges:
        if edge.uid_a not in parent or edge.uid_b not in parent:
            continue
        ra = find(edge.uid_a)
        rb = find(edge.uid_b)
        if ra == rb:
            continue
        conflict_reason = cluster_conflict(ra, rb)
        if conflict_reason is not None and edge.method != "human_approved":
            blocked.append((edge.uid_a, edge.uid_b, edge.weight, conflict_reason))
            continue
        # Union smaller into larger
        if len(members[ra]) < len(members[rb]):
            ra, rb = rb, ra
        parent[rb] = ra
        members[ra].update(members[rb])
        del members[rb]

    return ClusteringResult(clusters=list(members.values()), blocked_merges=blocked)
