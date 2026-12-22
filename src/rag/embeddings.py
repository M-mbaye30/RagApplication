# src/rag/embeddings.py
"""Module pour la génération d'embeddings avec cache en mémoire."""

import os
from typing import Dict, List, Optional
from sentence_transformers import SentenceTransformer
from src.monitoring import get_logger

logger = get_logger("embeddings")

# On autorise de spécifier le chemin via env var, sinon on utilise le nom du modèle HuggingFace standard
LOCAL_MODEL_PATH = os.getenv("EMBEDDINGS_MODEL_PATH", "intfloat/multilingual-e5-small")

# Les modèles E5 attendent « query: » devant les questions et « passage: » devant les documents.
_IS_E5 = "e5" in os.path.basename(LOCAL_MODEL_PATH.rstrip("/")).lower()
QUERY_PREFIX = "query: " if _IS_E5 else ""
PASSAGE_PREFIX = "passage: " if _IS_E5 else ""

logger.info(f"🔍 Chargement du modèle d'embedding : {LOCAL_MODEL_PATH}...")

try:
    embedding_model = SentenceTransformer(LOCAL_MODEL_PATH, device="cpu")
    logger.info("✅ Modèle chargé avec succès")
except Exception as e:
    logger.error(f"❌ Impossible de charger le modèle {LOCAL_MODEL_PATH}: {e}")
    raise

# Cache en mémoire : texte → vecteur
# Évite de recalculer l'embedding pour des questions identiques.
_cache: Dict[str, List[float]] = {}


def generate_embedding(text: str) -> Optional[List[float]]:
    """
    Génère un vecteur d'embedding pour un texte donné.
    Retourne le résultat depuis le cache si la même question a déjà été traitée.
    """
    if text in _cache:
        logger.info(f"embedding | cache_hit | text_len={len(text)}")
        return _cache[text]

    try:
        embedding = embedding_model.encode(QUERY_PREFIX + text, normalize_embeddings=True)
        result = embedding.tolist()
        _cache[text] = result
        logger.info(f"embedding | cache_miss | text_len={len(text)} | dim={len(result)}")
        return result
    except Exception as e:
        logger.error(f"embedding | error | {e}")
        return None


def embed_passages(texts: List[str]) -> List[List[float]]:
    """Vecteurs des passages à indexer (même modèle que les questions)."""
    return embedding_model.encode(
        [PASSAGE_PREFIX + t for t in texts], normalize_embeddings=True, batch_size=32
    ).tolist()


def get_cache_stats() -> Dict[str, int]:
    return {"cached_embeddings": len(_cache)}
