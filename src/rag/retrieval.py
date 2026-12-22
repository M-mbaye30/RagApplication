# src/rag/retrieval.py
"""Module pour la recherche et le re-ranking de documents"""

import requests
from typing import List, Dict


def rerank_documents(
    query: str,
    documents: List[str],
    reranker_url: str,
    top_k: int = 5,
    timeout: float = 10.0,
) -> List[Dict]:
    """
    Réordonne les documents par pertinence via le service de reranking.
    
    Args:
        query: La question de l'utilisateur
        documents: Liste des contenus de documents
        reranker_url: URL du service de reranking
        
    Returns:
        Liste des `top_k` meilleurs documents avec leurs scores
    """
    try:
        response = requests.post(
            reranker_url,
            json={"query": query, "documents": documents},
            timeout=timeout,
        )
        response.raise_for_status()
        
        reranked = response.json().get("scores", [])
        return reranked[:top_k]
        
    except requests.exceptions.RequestException as e:
        # Fallback: retourner les documents tels quels avec score fictif
        print(f"⚠️ Erreur service Re-ranking ({reranker_url}): {e}")
        return [{"document": doc, "score": 0.0} for doc in documents[:top_k]]
