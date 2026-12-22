"""GraphRAG retrieval — entity matching + 2-hop traversal via NetworkX."""

import json
from pathlib import Path
from typing import List, Tuple

import networkx as nx

_G: nx.DiGraph | None = None
_G_undirected: nx.Graph | None = None


def _load_graphs(graph_path: str) -> tuple[nx.DiGraph, nx.Graph]:
    """Load graph.json once and cache both directed and undirected versions."""
    global _G, _G_undirected
    if _G is None:
        p = Path(graph_path)
        if not p.exists():
            _G = nx.DiGraph()
            _G_undirected = nx.Graph()
        else:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            # graph.json was produced by nx.node_link_data(G, edges="edges")
            _G = nx.node_link_graph(data, edges="edges")
            _G_undirected = _G.to_undirected()
    return _G, _G_undirected


def _find_matching_nodes(query: str, G: nx.DiGraph, top_k: int = 6) -> List[str]:
    """Return node IDs whose label appears verbatim in the query (min 4 chars, longest first)."""
    query_lower = query.lower()
    matched = [n for n in G.nodes() if len(n) >= 4 and n.lower() in query_lower]
    matched.sort(key=len, reverse=True)
    return matched[:top_k]


def retrieve_graph_context(
    query: str,
    graph_path: str,
    max_triplets: int = 20,
) -> str:
    """
    Given a query, walk the knowledge graph up to 2 hops from matched entities
    and return the induced subgraph as structured text for the LLM.
    Returns "" if no entity matches.

    Why 2 hops: 1 hop gives only direct neighbours (often too narrow); 3+ hops
    trigger a "snowball" effect that floods the context with noise. 2 hops
    captures indirect relationships (e.g. État → Stratégie → Risque_de_change)
    without exploding the neighbourhood size.
    """
    G, G_undi = _load_graphs(graph_path)
    if G.number_of_nodes() == 0:
        return ""

    matched = _find_matching_nodes(query, G)
    if not matched:
        return ""

    # Collect every node reachable within 2 hops (undirected — relation direction
    # shouldn't block traversal when exploring the knowledge neighbourhood)
    neighborhood: set = set()
    for seed in matched:
        if seed in G_undi:
            reachable = nx.single_source_shortest_path_length(G_undi, seed, cutoff=2)
            neighborhood.update(reachable.keys())

    if not neighborhood:
        return ""

    # Extract directed edges from the induced subgraph (preserves relation labels)
    subgraph = G.subgraph(neighborhood)
    triplets: List[Tuple[str, str, str]] = [
        (u, v, d.get("label", "→"))
        for u, v, d in subgraph.edges(data=True)
    ][:max_triplets]

    if not triplets:
        return ""

    entities_label = ", ".join(matched[:4])
    lines = [f"• {s} [{r}] {o}" for s, r, o in triplets]
    return f"Entités détectées : {entities_label}\n" + "\n".join(lines)


def get_graph_stats(graph_path: str) -> dict:
    """Return {nodes, edges} counts for sidebar display."""
    G, _ = _load_graphs(graph_path)
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()}
