"""Construit graph.json à partir de triplets.jsonl.

- Les variantes d'écriture d'une même entité (« Etat », « État », « état ») sont fusionnées.
- Chaque relation garde le document et la page d'où elle a été extraite.
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent


def normalize(name: str) -> str:
    """Forme de comparaison : sans casse, accents ni ponctuation de bord."""
    text = unicodedata.normalize("NFKD", name.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\s\-–—_’']+", " ", text).strip(" .;:,")


def build_graph(records) -> nx.DiGraph:
    spellings = defaultdict(Counter)
    types = defaultdict(Counter)
    edges = {}
    for record in records:
        meta = record.get("metadata", {})
        for t in record.get("triplets", []):
            if not all(isinstance(t.get(k), str) and normalize(t[k]) for k in ("sujet", "objet", "relation")):
                continue
            source, target = normalize(t["sujet"]), normalize(t["objet"])
            for key, name, kind in (
                (source, t["sujet"], t.get("type_sujet")), (target, t["objet"], t.get("type_objet"))
            ):
                spellings[key][name.strip()] += 1
                types[key][kind or "CONCEPT"] += 1
            if source == target:
                continue
            edge = edges.setdefault((source, target), {"labels": [], "meta": meta})
            if normalize(t["relation"]) not in map(normalize, edge["labels"]):
                edge["labels"].append(t["relation"])

    # Garder l'écriture accentuée si elle existe, puis la plus fréquente.
    names = {
        key: max(c, key=lambda n: (sum(unicodedata.category(ch)[0] == "L" and ord(ch) > 127 for ch in n), c[n]))
        for key, c in spellings.items()
    }
    G = nx.DiGraph()
    for key, name in names.items():
        G.add_node(name, type=types[key].most_common(1)[0][0])
    for (source, target), edge in edges.items():
        G.add_edge(
            names[source], names[target],
            label=" / ".join(edge["labels"]),
            source_doc=edge["meta"].get("source", ""),
            page=edge["meta"].get("page"),
        )
    return G


def main():
    with open(HERE / "triplets.jsonl", encoding="utf-8") as f:
        G = build_graph(json.loads(line) for line in f if line.strip())
    print(f"Graphe construit avec {G.number_of_nodes()} nœuds et {G.number_of_edges()} relations.")
    with open(HERE / "graph.json", "w", encoding="utf-8") as f:
        json.dump(nx.node_link_data(G, edges="edges"), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
