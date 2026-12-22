# src/api.py
"""API REST FastAPI — découple le backend RAG du frontend Streamlit."""

import os
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.chromadb_compat import chromadb
from src.config import Config
from src.rag.embeddings import generate_embedding, get_cache_stats
from src.rag.retrieval import rerank_documents
from src.rag.generation import generate_response_stream
from src.rag.hybrid_search import BM25Index, reciprocal_rank_fusion
from src.rag.query_rewriter import rewrite_query
from src.rag.intent import detect_small_talk
from src.security.validators import validate_and_warn_injection, create_safe_prompt
from src.monitoring import get_logger, log_step

os.environ["ANONYMIZED_TELEMETRY"] = "False"
logger = get_logger("api")

FEEDBACK_PATH = Path("feedback/feedback.json")
FEEDBACK_PATH.parent.mkdir(exist_ok=True)

# État global initialisé au démarrage
_state: Dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    chroma_client = chromadb.PersistentClient(path=Config.CHROMA_PATH)
    _state["collection"] = chroma_client.get_collection(Config.COLLECTION_NAME)

    all_docs = _state["collection"].get(include=["documents", "metadatas"])
    _state["bm25_index"] = BM25Index(
        all_docs.get("documents", []),
        all_docs.get("metadatas", []) or [],
    )
    n = _state["collection"].count()
    logger.info(f"API démarrée — {n} documents indexés")
    yield
    logger.info("API arrêtée")


app = FastAPI(
    title="KNOW-SN RAG API",
    description="API de recherche documentaire sur les budgets officiels du Sénégal",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Modèles Pydantic ────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    history: Optional[List[Dict]] = []


class SourceDoc(BaseModel):
    content: str
    score: float
    source: str
    page: int


class QueryResponse(BaseModel):
    answer: str
    rewritten_question: str
    sources: List[SourceDoc]
    processing_time_ms: float


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: str  # "positive" | "negative"
    comment: Optional[str] = ""


# ── Endpoints ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Vérifie que l'API et ChromaDB sont opérationnels."""
    try:
        n = _state["collection"].count()
        cache = get_cache_stats()
        return {
            "status": "ok",
            "docs_indexed": n,
            "embedding_cache_size": cache["cached_embeddings"],
            "timestamp": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service indisponible : {e}")


@app.get("/stats")
def stats():
    """Statistiques globales du système."""
    try:
        n = _state["collection"].count()
        cache = get_cache_stats()

        fb_count = 0
        positive = 0
        if FEEDBACK_PATH.exists():
            feedbacks = json.loads(FEEDBACK_PATH.read_text())
            fb_count = len(feedbacks)
            positive = sum(1 for f in feedbacks if f.get("rating") == "positive")

        return {
            "docs_indexed": n,
            "embedding_cache_entries": cache["cached_embeddings"],
            "total_feedbacks": fb_count,
            "positive_feedbacks": positive,
            "negative_feedbacks": fb_count - positive,
            "satisfaction_rate": round(positive / fb_count, 2) if fb_count else None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Point d'entrée principal du pipeline RAG."""
    t_start = time.perf_counter()
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")

    # Small talk → réponse directe
    is_small_talk, small_talk_resp = detect_small_talk(question)
    if is_small_talk:
        return QueryResponse(
            answer=small_talk_resp,
            rewritten_question=question,
            sources=[],
            processing_time_ms=0.0,
        )

    # Sécurité
    clean_question, _, _ = validate_and_warn_injection(question)

    # Query rewriting
    with log_step(logger, "query_rewrite"):
        rewritten = rewrite_query(clean_question, request.history or [])

    # Embedding
    with log_step(logger, "embedding"):
        query_vector = generate_embedding(rewritten)
    if not query_vector:
        raise HTTPException(status_code=500, detail="Erreur lors de la génération de l'embedding.")

    # Recherche vectorielle
    with log_step(logger, "vector_search"):
        results = _state["collection"].query(
            query_embeddings=[query_vector],
            n_results=15,
            include=["documents", "metadatas", "distances"],
        )
        vector_docs = []
        if results and results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                dist = results["distances"][0][i] if results["distances"] else None
                if dist is not None and dist > Config.SIMILARITY_THRESHOLD:
                    continue
                vector_docs.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": dist,
                })

    # BM25 + RRF
    with log_step(logger, "bm25_rrf"):
        bm25_docs = _state["bm25_index"].search(rewritten, k=15)
        fused = reciprocal_rank_fusion(vector_docs, bm25_docs)[:10]

    if not fused:
        return QueryResponse(
            answer="Je n'ai pas trouvé d'informations pertinentes pour cette question dans les documents disponibles.",
            rewritten_question=rewritten,
            sources=[],
            processing_time_ms=round((time.perf_counter() - t_start) * 1000, 1),
        )

    # Reranking
    with log_step(logger, "reranking", {"n_docs": len(fused)}):
        doc_contents = [d["content"] for d in fused]
        doc_meta = {d["content"]: d.get("metadata", {}) for d in fused}
        reranked = rerank_documents(rewritten, doc_contents, Config.RERANKER_URL)

    # Génération (non-streaming pour l'API REST)
    top_docs = reranked[:3]
    context_str = "\n\n".join(item["document"] for item in top_docs)
    prompt = create_safe_prompt(
        user_query=clean_question,
        context=context_str,
        system_role="assistant expert en documents officiels du Sénégal",
    )

    with log_step(logger, "generation"):
        full_answer = ""
        stream = generate_response_stream(prompt, Config.LLM_MODEL, history=request.history)
        for chunk in stream:
            if chunk.choices[0].delta.content:
                full_answer += chunk.choices[0].delta.content

    sources = [
        SourceDoc(
            content=item["document"][:300],
            score=round(float(item.get("score", 0.0)), 4),
            source=doc_meta.get(item["document"], {}).get("source", ""),
            page=doc_meta.get(item["document"], {}).get("page", 0),
        )
        for item in top_docs
    ]

    processing_ms = round((time.perf_counter() - t_start) * 1000, 1)
    logger.info(f"query_complete | total={processing_ms}ms | sources={len(sources)}")

    return QueryResponse(
        answer=full_answer,
        rewritten_question=rewritten,
        sources=sources,
        processing_time_ms=processing_ms,
    )


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    """Enregistre le feedback utilisateur (👍/👎) dans un fichier JSON."""
    if request.rating not in ("positive", "negative"):
        raise HTTPException(status_code=400, detail="rating doit être 'positive' ou 'negative'.")

    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": request.question,
        "answer_excerpt": request.answer[:200],
        "rating": request.rating,
        "comment": request.comment or "",
    }

    feedbacks = []
    if FEEDBACK_PATH.exists():
        try:
            feedbacks = json.loads(FEEDBACK_PATH.read_text())
        except json.JSONDecodeError:
            feedbacks = []

    feedbacks.append(entry)
    FEEDBACK_PATH.write_text(json.dumps(feedbacks, ensure_ascii=False, indent=2))
    logger.info(f"feedback | {request.rating} | question={request.question[:50]}")

    return {"status": "saved", "total_feedbacks": len(feedbacks)}
