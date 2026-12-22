# src/rag/hybrid_search.py
"""Recherche hybride : vectorielle + BM25 fusionnées via Reciprocal Rank Fusion (RRF)."""

import re
import unicodedata
from typing import List, Dict

from rank_bm25 import BM25Okapi


_STOPWORDS = set(
    "a ai au aux avec ce ces cette d dans de des du elle en est et eu il ils je l la le les leur "
    "lui mais ne nous on ou par pas pour qu que quel quelle quelles quels qui s sa se ses son sont "
    "sur t un une y combien comment quoi".split()
)


def _tokenize(text: str) -> List[str]:
    """Tokenisation pour le français : sans accents, sans mots vides, pluriels simples réduits."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = [t for t in re.findall(r"\w+", text) if t not in _STOPWORDS]
    return [t[:-1] if len(t) > 4 and t[-1] in "sx" else t for t in tokens]


class BM25Index:
    """Index BM25 construit sur l'ensemble du corpus au démarrage."""

    def __init__(self, documents: List[str], metadatas: List[Dict]):
        self.documents = documents
        self.metadatas = metadatas
        self._bm25 = BM25Okapi([_tokenize(doc) for doc in documents]) if documents else None

    def search(self, query: str, k: int = 15) -> List[Dict]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            {
                "content": self.documents[idx],
                "metadata": self.metadatas[idx],
                "distance": None,
            }
            for idx in top_indices
            if scores[idx] > 0  # Ignorer les documents avec score nul
        ]


def reciprocal_rank_fusion(
    vector_docs: List[Dict],
    bm25_docs: List[Dict],
    k: int = 60,
) -> List[Dict]:
    """
    Fusionne deux listes ranked via RRF.
    Score(doc) = Σ 1/(k + rang) sur chaque liste où le doc apparaît.
    k=60 est la valeur standard issue de la littérature (Cormack et al., 2009).
    """
    scores: Dict[str, Dict] = {}

    for rank, doc in enumerate(vector_docs):
        key = doc["content"]
        if key not in scores:
            scores[key] = {"rrf_score": 0.0, "data": doc}
        scores[key]["rrf_score"] += 1.0 / (k + rank + 1)

    for rank, doc in enumerate(bm25_docs):
        key = doc["content"]
        if key not in scores:
            scores[key] = {"rrf_score": 0.0, "data": doc}
        scores[key]["rrf_score"] += 1.0 / (k + rank + 1)

    sorted_docs = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    return [item["data"] for item in sorted_docs]
