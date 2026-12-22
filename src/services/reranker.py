# reranker_service.py

from fastapi import FastAPI
from pydantic import BaseModel
import os
from typing import List
from sentence_transformers import CrossEncoder

# --- Configuration ---
# Modèle CrossEncoder utilisé pour recalculer la pertinence des documents.
# 'ms-marco-MiniLM-L-6-v2' est un bon compromis performance/vitesse.
RERANKER_MODEL = os.environ.get('RERANKER_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
app = FastAPI(
    title="Service de Re-ranking",
    description="API pour réordonner les documents par pertinence sémantique",
    version="1.0.0"
)

# Initialisation du modèle de Re-ranking (chargé une seule fois)
print(f"Chargement du modèle de Re-ranking : {RERANKER_MODEL}...")
reranker = CrossEncoder(RERANKER_MODEL)
print("Modèle de Re-ranking chargé.")

# Schéma de données pour la requête POST
class RerankRequest(BaseModel):
    query: str
    documents: List[str]

@app.post("/rerank")
def rerank_documents(request: RerankRequest):
    """
    Endpoint principal pour le re-classement.
    
    Args:
        request (RerankRequest): Contient la requête utilisateur et la liste des documents candidats.
        
    Returns:
        dict: Liste des documents avec leurs scores de pertinence, triés du meilleur au moins bon.
    """
    if not request.documents:
        return {"scores": []}
        
    # Préparation des paires (query, document) pour le modèle
    pairs = [[request.query, doc] for doc in request.documents]
    
    # Calcul des scores
    scores = reranker.predict(pairs).tolist()
    
    # Construction de la réponse
    reranked_results = []
    for doc, score in zip(request.documents, scores):
        reranked_results.append({
            "document": doc,
            "score": float(score)
        })
        
    # Tri par score décroissant (le plus pertinent en premier)
    reranked_results.sort(key=lambda x: x['score'], reverse=True)
    
    return {"scores": reranked_results}

# Instructions pour le lancement :
# uvicorn reranker_service:app --host 0.0.0.0 --port 5000
