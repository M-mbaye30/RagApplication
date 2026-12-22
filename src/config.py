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
    LLM_MODEL = "gpt-4o-mini"
    RERANKER_URL = os.getenv("RERANKER_URL", "http://localhost:5000/rerank")

    # Seuil de similarité vectorielle (distance cosinus ChromaDB : 0=identique, 2=opposé)
    # En dessous de ce seuil = pertinent, au-dessus = non pertinent
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.8"))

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
        "Quelle est la stratégie de gestion de la dette à moyen terme?",
        "Quels sont les principaux objectifs du DPBEP 2026-2028?",
        "Donnez-moi un résumé des orientations budgétaires",
    ]
