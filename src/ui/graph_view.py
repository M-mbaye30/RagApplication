"""Affichage interactif du graphe : positions calculées avec NetworkX, dessin sur canvas."""

import json
import math
from pathlib import Path
from typing import Dict, List

import networkx as nx
import streamlit.components.v1 as components

TYPES = {
    "ACTEUR": {"label": "Acteur", "color": "#0F6B4F"},
    "CONCEPT": {"label": "Concept", "color": "#3B6FB6"},
    "STRATEGIE": {"label": "Stratégie", "color": "#C2571A"},
    "DOCUMENT": {"label": "Document", "color": "#7A4E9E"},
}
_TEMPLATE = Path(__file__).with_name("graph_view.html")
_ACCENTS = {
    "definit": "définit", "prevoit": "prévoit", "represente": "représente", "presente": "présente",
    "reduit": "réduit", "reduire": "réduire", "genere": "génère", "ete": "été", "revele": "révèle", "contribute": "contribue", "retrocede": "rétrocède",
    "elabore": "élaboré", "revise": "révisé", "estime": "estimé", "beneficie": "bénéficie",
}


def relation_label(label: str) -> str:
    """« VISE_A_REDUIRE » devient « vise à réduire »."""
    words = [_ACCENTS.get(w, w) for w in label.replace("_", " ").lower().split()]
    # « a » est la préposition « à », sauf en tête (« a mis en place ») ou avant « été ».
    return " ".join(
        "à" if w == "a" and i > 0 and words[i - 1] != "/" and words[i + 1:i + 2] != ["été"] else w
        for i, w in enumerate(words)
    )


def document_label(filename: str) -> str:
    return "DPBEP 2026-2028" if filename.startswith("DPBEP") else "Stratégie de la dette" if filename else ""


def overview(G: nx.DiGraph, limit: int) -> nx.DiGraph:
    """Les entités les plus reliées, limitées à la plus grande partie connexe."""
    if not len(G):
        return G
    main = G.subgraph(max(nx.weakly_connected_components(G), key=len))
    # Retirer peu à peu les entités les moins reliées garde un ensemble d'un seul tenant.
    kept = nx.Graph(main.to_undirected())
    while len(kept) > limit:
        node = min((n for n in kept if kept.degree(n) <= 1), key=lambda n: (G.degree(n), n), default=None)
        node = node if node is not None else min(kept, key=lambda n: (kept.degree(n), n))
        kept.remove_node(node)
    connected = max(nx.connected_components(kept), key=len)
    return G.subgraph(connected).copy()


def around(G: nx.DiGraph, entity: str, hops: int, limit: int) -> nx.DiGraph:
    """Voisinage d'une entité, les plus proches puis les plus reliées d'abord."""
    distance = nx.single_source_shortest_path_length(G.to_undirected(as_view=True), entity, cutoff=hops)
    kept: List[str] = sorted(distance, key=lambda n: (distance[n], -G.degree(n), n))[:limit]
    H = G.subgraph(kept)
    return H.subgraph(nx.node_connected_component(H.to_undirected(as_view=True), entity)).copy()


def from_triplets(G: nx.DiGraph, triplets: List[Dict]) -> nx.DiGraph:
    return G.edge_subgraph([(t["source"], t["target"]) for t in triplets]).copy()


def _payload(H: nx.DiGraph, G: nx.DiGraph, focus: List[str]) -> Dict:
    # Kamada-Kawai répartit mieux les entités ; un graphe en plusieurs morceaux demande spring_layout.
    # Ordre alphabétique : le même graphe garde la même disposition d'une visite à l'autre.
    U = nx.Graph()
    U.add_nodes_from(sorted(H))
    U.add_edges_from(sorted(H.edges()))
    if len(U) > 1 and nx.is_connected(U):
        layout = nx.kamada_kawai_layout(U)
    else:
        layout = nx.spring_layout(U, k=2.2 / math.sqrt(max(len(U), 1)), iterations=150, seed=7)
    index = {n: i for i, n in enumerate(H)}
    return {
        "nodes": [
            {
                "name": n,
                "type": TYPES.get(d.get("type"), TYPES["CONCEPT"])["label"],
                "color": TYPES.get(d.get("type"), TYPES["CONCEPT"])["color"],
                "x": float(layout[n][0]), "y": float(layout[n][1]),
                "degree": H.degree(n), "total": G.degree(n), "focus": n in focus,
            }
            for n, d in H.nodes(data=True)
        ],
        "edges": [
            {
                "s": index[u], "t": index[v], "label": relation_label(d.get("label", "")),
                "ref": f"{document_label(d.get('source_doc', ''))}, p. {d['page']}" if d.get("page") else "",
            }
            for u, v, d in H.edges(data=True)
        ],
    }


def show_graph(H: nx.DiGraph, G: nx.DiGraph, focus: List[str] = (), height: int = 620):
    """Affiche le sous-graphe H ; G sert à indiquer le nombre total de relations d'une entité."""
    # « < » est échappé pour qu'un nom d'entité ne puisse pas fermer la balise script.
    data = json.dumps(_payload(H, G, list(focus)), ensure_ascii=False).replace("<", "\\u003c")
    html = _TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data).replace("__HEIGHT__", str(height))
    components.html(html, height=height + 4)
