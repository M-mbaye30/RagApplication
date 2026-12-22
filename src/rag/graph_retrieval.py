"""GraphRAG : repère les entités de la question et parcourt leur voisinage à 2 sauts."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import networkx as nx


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " " + re.sub(r"[^\w%]+", " ", text).strip() + " "


@lru_cache(maxsize=2)
def load_graph(graph_path: str) -> nx.DiGraph:
    path = Path(graph_path)
    if not path.exists():
        return nx.DiGraph()
    return nx.node_link_graph(json.loads(path.read_text(encoding="utf-8")), edges="edges")


def find_entities(query: str, G: nx.DiGraph, top_k: int = 6) -> List[str]:
    """Entités citées en toutes lettres dans la question (mots entiers), les plus longues d'abord."""
    text = _normalize(query)
    matched = [n for n in G if len(n) >= 3 and not n.isdigit() and _normalize(n) in text]
    return sorted(matched, key=lambda n: (-len(n), n))[:top_k]


def retrieve_graph(query: str, graph_path: str, max_triplets: int = 20) -> Dict:
    """Retourne {entities, triplets} pour la question.

    Deux sauts : un seul donne souvent trop peu de contexte, trois ramènent des centaines
    de relations sans rapport. Les relations les plus proches des entités passent d'abord.
    """
    G = load_graph(graph_path)
    entities = find_entities(query, G)
    if not entities:
        return {"entities": [], "triplets": []}

    distance: Dict[str, int] = {}
    undirected = G.to_undirected(as_view=True)
    for entity in entities:
        for node, d in nx.single_source_shortest_path_length(undirected, entity, cutoff=2).items():
            distance[node] = min(d, distance.get(node, d))

    edges = sorted(
        G.subgraph(distance).edges(data=True),
        key=lambda e: (distance[e[0]] + distance[e[1]], -G.degree(e[0]) - G.degree(e[1]), e[0], e[1]),
    )
    return {
        "entities": entities,
        "triplets": [
            {"source": u, "relation": d.get("label", ""), "target": v,
             "document": d.get("source_doc", ""), "page": d.get("page")}
            for u, v, d in edges[:max_triplets]
        ],
    }


def format_graph_context(graph: Dict) -> str:
    """Texte transmis au modèle de langage."""
    if not graph["triplets"]:
        return ""
    lines = [
        f"• {t['source']} [{t['relation']}] {t['target']}" + (f" (page {t['page']})" if t["page"] else "")
        for t in graph["triplets"]
    ]
    return "Entités détectées : " + ", ".join(graph["entities"]) + "\n" + "\n".join(lines)


def get_graph_stats(graph_path: str) -> dict:
    G = load_graph(graph_path)
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()}
