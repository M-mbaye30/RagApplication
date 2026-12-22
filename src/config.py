# config.py
"""Configuration pour l'application RAG - gère dev vs production"""

import os

class Config:
    """Configuration de l'application"""
    
    # Environment: 'development' ou 'production'
    # En production, certaines fonctionnalités de debug sont désactivées.
    ENVIRONMENT = os.getenv('ENVIRONMENT', 'production')
    DEBUG = ENVIRONMENT == 'development'
    
    # Configuration ChromaDB
    COLLECTION_NAME = "PdfRAGCollection"
    CHROMA_PATH = "./vectorstore"
    
    # Configuration LLM
    # gpt-4o-mini est arrêté par OpenAI le 14 janvier 2027 ; gpt-6-luna est le remplaçant recommandé.
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")
    # Effort de raisonnement des modèles récents ("none" = réponse la plus rapide).
    LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none")
    # Re-classement facultatif : vide = désactivé. Sur nos questions en français, il dégrade
    # le classement obtenu avec multilingual-e5-small (voir README, Évaluation).
    RERANKER_URL = os.getenv("RERANKER_URL", "")

    RERANKER_TIMEOUT = float(os.getenv("RERANKER_TIMEOUT", "10"))

    # Nombre de passages : par moteur de recherche, envoyés au re-classement, puis au LLM
    RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "15"))
    RERANK_K = int(os.getenv("RERANK_K", "10"))
    CONTEXT_K = int(os.getenv("CONTEXT_K", "5"))

    # GraphRAG — chemin vers le graphe de connaissances pré-construit
    GRAPH_PATH = os.getenv("GRAPH_PATH", "./knowledge_graph/graph.json")
    
    # Désactiver la télémétrie ChromaDB en production
    if ENVIRONMENT == 'production':
        os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    
    # Informations de l'application
    APP_TITLE = "KNOW-SN RAG"
    APP_SUBTITLE = "Système intelligent de recherche documentaire"
    APP_DESCRIPTION = "Assistant IA pour l'analyse de documents officiels du Sénégal"
    
    # Exemples de questions affichées dans l'interface
    SAMPLE_QUESTIONS = [
        "Quel est le déficit budgétaire prévu pour 2026\u00a0?",
        "Quelle stratégie de gestion de la dette est recommandée\u00a0?",
        "Quel est le rôle du FMI dans la stratégie de la dette\u00a0?",
    ]
