# app.py - Point d'entrée principal de l'application RAG

import json
import os
import sys
import time
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from typing import List, Dict

import streamlit as st

# Import configuration
from src.chromadb_compat import chromadb
from src.config import Config

# Import modules RAG
from src.rag.embeddings import generate_embedding
from src.rag.retrieval import extract_metadata_from_query, rerank_documents
from src.rag.generation import generate_response_stream
from src.rag.intent import detect_small_talk
from src.rag.hybrid_search import BM25Index, reciprocal_rank_fusion
from src.rag.query_rewriter import rewrite_query
from src.rag.graph_retrieval import retrieve_graph_context, get_graph_stats
from src.monitoring import get_logger

logger = get_logger("app")

# Fichier de feedback persistant
_FEEDBACK_PATH = Path("feedback/feedback.json")
_FEEDBACK_PATH.parent.mkdir(exist_ok=True)


def _save_feedback(question: str, answer: str, rating: str):
    """Sauvegarde un feedback 👍/👎 dans feedback/feedback.json."""
    feedbacks = []
    if _FEEDBACK_PATH.exists():
        try:
            feedbacks = json.loads(_FEEDBACK_PATH.read_text())
        except json.JSONDecodeError:
            feedbacks = []
    feedbacks.append({
        "timestamp": datetime.utcnow().isoformat(),
        "question": question,
        "answer_excerpt": answer[:200],
        "rating": rating,
    })
    _FEEDBACK_PATH.write_text(json.dumps(feedbacks, ensure_ascii=False, indent=2))
    logger.info(f"feedback | {rating} | question={question[:50]}")


def _show_feedback_widget(msg_idx: int, question: str, answer: str):
    """Affiche les boutons 👍/👎 pour une réponse RAG."""
    fb_key = f"fb_{msg_idx}"
    if st.session_state.get(fb_key):
        icon = "👍" if st.session_state[fb_key] == "positive" else "👎"
        st.caption(f"{icon} Merci pour votre retour !")
        return
    st.caption("Cette réponse vous a-t-elle aidé ?")
    c1, c2, _ = st.columns([1, 1, 10])
    if c1.button("👍", key=f"up_{msg_idx}"):
        _save_feedback(question, answer, "positive")
        st.session_state[fb_key] = "positive"
        st.rerun()
    if c2.button("👎", key=f"down_{msg_idx}"):
        _save_feedback(question, answer, "negative")
        st.session_state[fb_key] = "negative"
        st.rerun()

# Import modules sécurité
from src.security.validators import (
    validate_and_warn_injection,
    create_safe_prompt
)

# Désactiver la télémétrie ChromaDB
os.environ['ANONYMIZED_TELEMETRY'] = 'False'

# --- Custom CSS ---
def load_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: #F7F8FA;
    }

    /* ── Masquer les éléments Streamlit superflus ── */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }

    /* ── Header ── */
    .app-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 1.25rem 0 1rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
    }
    .app-logo {
        width: 40px; height: 40px;
        background: linear-gradient(135deg, #1B4F72 0%, #2E86C1 100%);
        border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.2rem; flex-shrink: 0;
    }
    .app-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1B2631;
        margin: 0; line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.8rem;
        color: #7F8C8D;
        margin: 0; line-height: 1.4;
    }
    .app-badge {
        margin-left: auto;
        background: #EBF5FB;
        color: #1B4F72;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        border: 1px solid #AED6F1;
        white-space: nowrap;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E8EDF2;
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        font-size: 0.75rem;
        font-weight: 600;
        color: #95A5A6;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 1.2rem;
        margin-bottom: 0.5rem;
    }
    .doc-chip {
        display: inline-flex; align-items: center; gap: 0.4rem;
        background: #EBF5FB; color: #1B4F72;
        font-size: 0.72rem; font-weight: 500;
        padding: 0.3rem 0.65rem;
        border-radius: 20px; border: 1px solid #AED6F1;
        margin: 0.2rem 0.1rem;
    }
    .stat-row {
        display: flex; align-items: center; gap: 0.5rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid #F0F3F4;
        font-size: 0.82rem; color: #566573;
    }
    .stat-row strong { color: #1B2631; margin-left: auto; }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        border-radius: 12px !important;
        margin-bottom: 0.5rem !important;
    }

    /* ── Source cards ── */
    .source-section-title {
        font-size: 0.72rem;
        font-weight: 600;
        color: #95A5A6;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin: 1.2rem 0 0.5rem;
    }
    .source-compact-summary {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
        width: 100%;
        padding: 0.15rem 0.1rem;
    }
    .source-compact-main {
        min-width: 0;
        flex: 1;
    }
    .source-compact-title-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.18rem;
    }
    .source-num {
        font-size: 0.68rem; font-weight: 700;
        color: #FFFFFF; background: #2E86C1;
        border-radius: 999px; min-width: 20px; height: 20px;
        display: inline-flex; align-items: center; justify-content: center;
        flex-shrink: 0;
    }
    .source-filename {
        font-size: 0.83rem; font-weight: 600; color: #1B2631;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .source-meta-line {
        font-size: 0.73rem;
        color: #7B8A97;
        margin-bottom: 0.22rem;
    }
    .source-preview {
        font-size: 0.79rem;
        color: #4A5568;
        line-height: 1.45;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .source-score {
        font-size: 0.68rem; font-weight: 600;
        color: #1B4F72; background: #F4FAFE;
        border: 1px solid #CFE6F8;
        padding: 0.12rem 0.48rem; border-radius: 999px;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .source-detail-meta {
        font-size: 0.76rem;
        color: #7B8A97;
        margin-bottom: 0.55rem;
    }
    .source-detail-text {
        font-size: 0.84rem;
        color: #334155;
        line-height: 1.6;
    }

    .source-compact-card {
        background: #FFFFFF;
        border: 1px solid #E8EDF2;
        border-radius: 10px;
        margin: 0.35rem 0;
        overflow: hidden;
    }
    .source-compact-card summary {
        list-style: none;
        cursor: pointer;
        padding: 0.65rem 0.85rem;
    }
    .source-compact-card summary::-webkit-details-marker {
        display: none;
    }
    .source-compact-card[open] summary {
        border-bottom: 1px solid #F1F5F9;
    }
    .source-compact-card-body {
        padding: 0 0.85rem 0.8rem 0.85rem;
    }

    /* ── Progress bar ── */
    .pipeline-bar {
        display: flex; align-items: center; gap: 0;
        background: #1B2631;
        border-radius: 8px;
        padding: 0.55rem 1rem;
        margin: 0.6rem 0;
        overflow-x: auto;
    }
    .pipeline-step {
        display: flex; align-items: center; gap: 0.35rem;
        white-space: nowrap; font-size: 0.78rem;
    }
    .pipeline-step + .pipeline-step::before {
        content: '›';
        color: #4A5568; margin: 0 0.5rem; font-size: 1rem;
    }
    .step-dot {
        width: 7px; height: 7px; border-radius: 50%;
        flex-shrink: 0;
    }
    .step-done   .step-dot { background: #27AE60; }
    .step-active .step-dot { background: #F39C12; animation: pulse 1s infinite; }
    .step-wait   .step-dot { background: #4A5568; }
    .step-done   span { color: #BDC3C7; }
    .step-active span { color: #F5CBA7; font-weight: 600; }
    .step-wait   span { color: #4A5568; }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

    /* ── Feedback ── */
    .feedback-row {
        display: flex; align-items: center; gap: 0.5rem;
        margin-top: 0.6rem;
        font-size: 0.78rem; color: #95A5A6;
    }

    /* ── Boutons Streamlit ── */
    .stButton > button {
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        border: 1px solid #E2E8F0 !important;
        background: #FFFFFF !important;
        color: #1B2631 !important;
        transition: all 0.15s !important;
    }
    .stButton > button:hover {
        border-color: #2E86C1 !important;
        color: #2E86C1 !important;
        background: #EBF5FB !important;
    }

    /* ── Chat input ── */
    [data-testid="stChatInput"] textarea {
        border-radius: 12px !important;
        border: 1.5px solid #E2E8F0 !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: #2E86C1 !important;
        box-shadow: 0 0 0 3px rgba(46,134,193,0.12) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# --- Initialisation ChromaDB ---
@st.cache_resource
def get_chroma_client():
    """Initialise et retourne le client ChromaDB."""
    try:
        client = chromadb.PersistentClient(path=Config.CHROMA_PATH)
        if Config.DEBUG:
            st.success(f"Connecté à ChromaDB ({Config.CHROMA_PATH})")
        return client
    except Exception as e:
        st.error(f"Erreur de connexion à la base de données : {e}")
        return None


client = get_chroma_client()
if not client:
    st.stop()

# Créer ou récupérer la collection
try:
    collection = client.get_or_create_collection(
        name=Config.COLLECTION_NAME,
        metadata={"description": "Documents PDF du Sénégal"}
    )
except Exception as e:
    st.error(f"Erreur lors de l'initialisation : {e}")
    st.stop()


@st.cache_resource
def build_bm25_index(_collection) -> BM25Index:
    """Charge tous les chunks depuis ChromaDB et construit l'index BM25 (exécuté une seule fois)."""
    try:
        all_docs = _collection.get(include=["documents", "metadatas"])
        documents = all_docs.get("documents", [])
        metadatas = all_docs.get("metadatas", []) or [{} for _ in documents]
        return BM25Index(documents, metadatas)
    except Exception as e:
        st.warning(f"Index BM25 indisponible, recherche vectorielle seule : {e}")
        return None


bm25_index = build_bm25_index(collection)


# --- Fonctions RAG ---
def retrieve_context_advanced(
    query: str,
    collection,
    k: int = 15,
    progress_placeholder=None,
) -> List[Dict]:
    """Recherche hybride (vectorielle + BM25) + reranking avec indicateur de progression."""

    steps = [
        "Reformulation Terminée",
        "Récupération Hybride Terminée",
        "Re-classement Terminé",
        "Génération Terminée",
    ]

    STEP_LABELS = ["Reformulation", "Recherche hybride", "Re-classement", "Génération"]

    def update_progress(current_step_index):
        if not progress_placeholder:
            return
        html = '<div class="pipeline-bar">'
        for i, label in enumerate(STEP_LABELS):
            if i < current_step_index:
                cls = "step-done"
            elif i == current_step_index:
                cls = "step-active"
            else:
                cls = "step-wait"
            html += f'<div class="pipeline-step {cls}"><div class="step-dot"></div><span>{label}</span></div>'
        html += '</div>'
        progress_placeholder.markdown(html, unsafe_allow_html=True)

    # Étape 1 : Embedding de la requête (reformulation déjà faite en amont)
    update_progress(0)
    query_vector = generate_embedding(query)
    if not query_vector:
        st.error("Impossible de traiter la requête")
        return []

    # Étape 2 : Recherche hybride (vectorielle + BM25 → RRF)
    update_progress(1)
    try:
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        vector_docs = []
        if results and results["documents"] and len(results["documents"][0]) > 0:
            for i, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][i] if results["distances"] else None
                if distance is not None and distance > Config.SIMILARITY_THRESHOLD:
                    continue
                vector_docs.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": distance,
                })
    except Exception as e:
        st.error(f"Erreur lors de la recherche vectorielle : {e}")
        return []

    # BM25 search + fusion RRF
    if bm25_index is not None:
        bm25_docs = bm25_index.search(query, k=k)
        fused_docs = reciprocal_rank_fusion(vector_docs, bm25_docs)
    else:
        fused_docs = vector_docs

    if not fused_docs:
        return []

    # Étape 3 : Reranking sur le top 10 fusionné
    update_progress(2)
    top_fused = fused_docs[:10]
    documents_content = [doc["content"] for doc in top_fused]
    doc_to_metadata = {doc["content"]: doc.get("metadata", {}) for doc in top_fused}
    reranked = rerank_documents(query, documents_content, Config.RERANKER_URL)

    return [
        {
            "document": item.get("document", ""),
            "score": float(item.get("score", 0.0)),
            "metadata": doc_to_metadata.get(item.get("document", ""), {}),
        }
        for item in reranked
    ]


def display_source_cards(sources: List[Dict]):
    st.markdown('<p class="source-section-title">Sources consultées</p>', unsafe_allow_html=True)
    for i, source in enumerate(sources, 1):
        doc      = source["document"]
        score    = source["score"]
        metadata = source["metadata"]
        filename = metadata.get("source", "Document")
        short_name = filename.split("/")[-1].replace(".pdf", "").replace("_", " ")
        page_num   = metadata.get("page", "—")
        preview = doc[:180].strip() + ("…" if len(doc) > 180 else "")
        score_label = "Score élevé" if score >= 5 else "Score modéré" if score >= 2 else "Score faible"

        st.markdown(f"""
        <details class="source-compact-card">
            <summary>
                <div class="source-compact-summary">
                    <div class="source-compact-main">
                        <div class="source-compact-title-row">
                            <span class="source-num">{i}</span>
                            <span class="source-filename">{short_name}</span>
                        </div>
                        <div class="source-meta-line">Page {page_num} • {score_label}</div>
                        <div class="source-preview">{preview}</div>
                    </div>
                    <span class="source-score">{score:.2f}</span>
                </div>
            </summary>
            <div class="source-compact-card-body">
                <div class="source-detail-meta">{short_name} • Page {page_num} • Score {score:.3f}</div>
                <div class="source-detail-text">{doc}</div>
            </div>
        </details>
        """, unsafe_allow_html=True)


def _display_graph_context(graph_ctx: str):
    """Affiche le contexte GraphRAG sous forme de carte repliable."""
    lines = graph_ctx.split("\n")
    header_line = lines[0] if lines else ""
    triplet_lines = lines[1:] if len(lines) > 1 else []

    triplets_html = "".join(
        f'<div style="font-size:0.79rem;color:#334155;padding:0.18rem 0;">{line}</div>'
        for line in triplet_lines if line.strip()
    )

    st.markdown(f"""
    <details class="source-compact-card" style="margin-top:0.5rem;">
        <summary>
            <div class="source-compact-summary">
                <div class="source-compact-main">
                    <div class="source-compact-title-row">
                        <span class="source-num" style="background:#7D3C98;">G</span>
                        <span class="source-filename">Contexte GraphRAG</span>
                    </div>
                    <div class="source-meta-line">{html_escape(header_line)}</div>
                </div>
                <span class="source-score" style="color:#7D3C98;border-color:#E8DAEF;background:#F9F3FF;">
                    {len(triplet_lines)} relations
                </span>
            </div>
        </summary>
        <div class="source-compact-card-body">
            {triplets_html}
        </div>
    </details>
    """, unsafe_allow_html=True)


# --- Interface Streamlit ---
st.set_page_config(
    page_title=Config.APP_TITLE,
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="app-header">
    <div class="app-logo">📚</div>
    <div>
        <p class="app-title">{Config.APP_TITLE}</p>
        <p class="app-subtitle">{Config.APP_SUBTITLE}</p>
    </div>
    <span class="app-badge">🇸🇳 Documents officiels</span>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Documents disponibles")
    st.markdown("""
    <span class="doc-chip">📄 DPBEP 2026-2028</span>
    <span class="doc-chip">📄 Stratégie dette MTT</span>
    """, unsafe_allow_html=True)

    st.markdown("### Base de connaissances")
    try:
        doc_count = collection.count()
        graph_stats = get_graph_stats(Config.GRAPH_PATH)
        st.markdown(f"""
        <div class="stat-row">Chunks indexés <strong>{doc_count}</strong></div>
        <div class="stat-row">Modèle LLM <strong>{Config.LLM_MODEL}</strong></div>
        <div class="stat-row">Recherche <strong>Hybride (BM25 + Dense)</strong></div>
        <div class="stat-row">Re-ranking <strong>CrossEncoder</strong></div>
        <div class="stat-row">GraphRAG nœuds <strong>{graph_stats["nodes"]}</strong></div>
        <div class="stat-row">GraphRAG relations <strong>{graph_stats["edges"]}</strong></div>
        """, unsafe_allow_html=True)
    except:
        pass

    st.markdown("### Exemples de questions")
    for question in Config.SAMPLE_QUESTIONS:
        if st.button(question, key=f"sample_{hash(question)}", use_container_width=True):
            st.session_state.sample_question = question

    if Config.DEBUG:
        st.markdown("---")
        st.markdown("### Dev")
        st.caption(f"Env: `{Config.ENVIRONMENT}` · Collection: `{Config.COLLECTION_NAME}`")
        if st.button("📊 Évaluation RAGAS", use_container_width=True):
            st.switch_page("pages/admin_evaluation.py")

# Gérer les questions d'exemple
if 'sample_question' in st.session_state:
    prompt = st.session_state.sample_question
    del st.session_state.sample_question
else:
    prompt = None

# Historique des messages
if "messages" not in st.session_state:
    st.session_state.messages = []

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("rag"):
            _show_feedback_widget(i, message.get("question", ""), message["content"])

# Zone de saisie (toujours visible)
user_input = st.chat_input("Posez votre question...")

# Gérer l'input (soit du bouton exemple, soit du chat input)
if not prompt and user_input:
    prompt = user_input

if prompt:
    # Détection small talk — réponse immédiate sans pipeline RAG
    is_small_talk, small_talk_response = detect_small_talk(prompt)
    if is_small_talk:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            st.markdown(small_talk_response)
        st.session_state.messages.append({"role": "assistant", "content": small_talk_response})
        st.stop()

    # Sécurité: Valider et détecter les injections
    clean_prompt, is_suspicious, warning_msg = validate_and_warn_injection(prompt)

    if is_suspicious:
        st.warning(warning_msg)
        st.info("Cette requête sera traitée avec des protections de sécurité renforcées.")

    # Historique de la conversation (hors small talk, max 6 messages = 3 échanges)
    conversation_history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages[-6:]
        if msg["role"] in ("user", "assistant")
    ]

    st.session_state.messages.append({"role": "user", "content": clean_prompt})
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        start_time = time.time()
        progress_placeholder = st.empty()

        # Query rewriting : rendre la question autonome si elle dépend de l'historique
        search_query = rewrite_query(clean_prompt, conversation_history) if conversation_history else clean_prompt

        if Config.DEBUG and search_query != clean_prompt:
            st.caption(f"🔄 Question reformulée : *{search_query}*")

        # GraphRAG : enrichissement structurel via le knowledge graph (rapide, aucun appel API)
        graph_ctx = retrieve_graph_context(search_query, Config.GRAPH_PATH)

        reranked_data = retrieve_context_advanced(
            search_query, collection, progress_placeholder=progress_placeholder
        )

        context = [item["document"] for item in reranked_data]

        if not context:
            st.info("Votre question ne semble pas concerner les documents disponibles (DPBEP, stratégie de gestion de la dette).")
            response = "Je suis spécialisé dans l'analyse des documents budgétaires officiels du Sénégal. Je n'ai pas trouvé d'informations pertinentes pour cette question. Essayez de reformuler en lien avec le budget, la dette ou les orientations économiques."
            st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            context_str = "\n\n".join(context)

            # Fusion : contexte vectoriel + contexte structurel du graphe
            if graph_ctx:
                full_context = (
                    context_str
                    + "\n\n<KNOWLEDGE_GRAPH>\n"
                    + "Les relations structurelles suivantes proviennent du graphe de connaissances "
                    "et complètent les passages documentaires ci-dessus :\n"
                    + graph_ctx
                    + "\n</KNOWLEDGE_GRAPH>"
                )
            else:
                full_context = context_str

            final_prompt = create_safe_prompt(
                user_query=clean_prompt,  # Question originale pour la réponse
                context=full_context,
                system_role="assistant expert en analyse de documents officiels du Sénégal",
            )

            # Étape 4 : Génération
            def _pipeline_bar(active: int):
                labels = ["Reformulation", "Recherche hybride", "Re-classement", "Génération"]
                html = '<div class="pipeline-bar">'
                for i, label in enumerate(labels):
                    cls = "step-done" if i < active else ("step-active" if i == active else "step-wait")
                    html += f'<div class="pipeline-step {cls}"><div class="step-dot"></div><span>{label}</span></div>'
                html += '</div>'
                return html

            if progress_placeholder:
                progress_placeholder.markdown(_pipeline_bar(3), unsafe_allow_html=True)

            try:
                stream = generate_response_stream(
                    final_prompt,
                    Config.LLM_MODEL,
                    history=conversation_history,
                )
                response = st.write_stream(stream)

                if progress_placeholder:
                    progress_placeholder.markdown(_pipeline_bar(4), unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Erreur lors de la génération de la réponse : {e}")
                response = "Une erreur technique s'est produite."

            msg_idx = len(st.session_state.messages)
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "rag": True,
                "question": clean_prompt,
            })

            if Config.DEBUG:
                end_time = time.time()
                st.caption(f"Temps de traitement : {end_time - start_time:.2f}s")

            st.markdown("---")
            display_source_cards(reranked_data)
            if graph_ctx:
                _display_graph_context(graph_ctx)
            _show_feedback_widget(msg_idx, clean_prompt, response)
