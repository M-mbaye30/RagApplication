# src/rag/retrieval.py
"""Module pour la recherche et le re-ranking de documents"""

import re
import requests
from typing import List, Dict


def extract_metadata_from_query(query: str) -> Dict:
    """
    Extrait les métadonnées d'une requête (ex: plage de pages).
    
    Args:
        query: La requête utilisateur
        
    Returns:
        Dictionnaire de métadonnées extraites
    """
    metadata = {}
    
    # Recherche de plage de pages (ex: "entre la page 10 et 20")
    match_range = re.search(r'(?:page|pages)\s+(\d+)\s+(?:à|et)\s+(\d+)', query, re.IGNORECASE)
    if match_range:
        min_page = int(match_range.group(1))
        max_page = int(match_range.group(2))
        metadata["page_range"] = {"min": min(min_page, max_page), "max": max(min_page, max_page)}
        return metadata
        
    # Recherche de page unique (ex: "page 15")
    match_single = re.search(r'(?:page|pages)\s+(\d+)', query, re.IGNORECASE)
    if match_single:
        page_num = int(match_single.group(1))
        metadata["page_range"] = {"min": page_num, "max": page_num}
        return metadata
        
    return metadata


def rerank_documents(query: str, documents: List[str], reranker_url: str) -> List[Dict]:
    """
    Réordonne les documents par pertinence via le service de reranking.
    
    Args:
        query: La question de l'utilisateur
        documents: Liste des contenus de documents
        reranker_url: URL du service de reranking
        
    Returns:
        Liste des 3 meilleurs documents avec leurs scores
    """
    try:
        response = requests.post(
            reranker_url,
            json={"query": query, "documents": documents}
        )
        response.raise_for_status()
        
        reranked = response.json().get("scores", [])
        return reranked[:3]  # Top 3
        
    except requests.exceptions.RequestException as e:
        # Fallback: retourner les documents tels quels avec score fictif
        print(f"⚠️ Erreur service Re-ranking ({reranker_url}): {e}")
        return [{"document": doc, "score": 0.0} for doc in documents][:3]
