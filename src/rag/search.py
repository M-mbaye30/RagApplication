"""Recherche complète, partagée par l'interface Streamlit et l'API REST."""

from typing import Callable, Dict, List, Optional

from src.config import Config
from src.rag.embeddings import generate_embedding
from src.rag.hybrid_search import BM25Index, reciprocal_rank_fusion
from src.rag.retrieval import rerank_documents


def vector_search(collection, query: str, k: int) -> List[Dict]:
    vector = generate_embedding(query)
    if not vector:
        return []
    results = collection.query(
        query_embeddings=[vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"content": doc, "metadata": meta or {}, "distance": dist}
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def retrieve(
    query: str,
    collection,
    bm25_index: Optional[BM25Index],
    on_step: Callable[[int], None] = lambda step: None,
) -> List[Dict]:
    """Recherche hybride, puis re-classement si un service est configuré. Retourne [{document, score, metadata}]."""
    on_step(1)
    fused = vector_search(collection, query, Config.RETRIEVAL_K)
    if bm25_index is not None:
        fused = reciprocal_rank_fusion(fused, bm25_index.search(query, Config.RETRIEVAL_K))
    candidates = fused[:Config.RERANK_K]
    if not candidates:
        return []

    if not Config.RERANKER_URL:
        return [
            {"document": doc["content"], "score": 0.0, "metadata": doc["metadata"]}
            for doc in candidates[:Config.CONTEXT_K]
        ]

    metadata = {doc["content"]: doc["metadata"] for doc in candidates}
    reranked = rerank_documents(
        query,
        list(metadata),
        Config.RERANKER_URL,
        top_k=Config.CONTEXT_K,
        timeout=Config.RERANKER_TIMEOUT,
    )
    return [
        {
            "document": item["document"],
            "score": float(item["score"]),
            "metadata": metadata.get(item["document"], {}),
        }
        for item in reranked
    ]
