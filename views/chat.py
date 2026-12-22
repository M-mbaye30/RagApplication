"""Assistant : question, réponse sourcée et graphe utilisé."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from src.chromadb_compat import chromadb
from src.config import Config
from src.monitoring import get_logger
from src.rag.generation import generate_response_stream
from src.rag.graph_retrieval import format_graph_context, get_graph_stats, load_graph, retrieve_graph
from src.rag.hybrid_search import BM25Index
from src.rag.intent import detect_small_talk
from src.rag.query_rewriter import rewrite_query
from src.rag.search import retrieve
from src.security.validators import create_safe_prompt, validate_and_warn_injection
from src.ui.graph_view import from_triplets, show_graph
from src.ui.style import legend, number, source_cards

logger = get_logger("app")
FEEDBACK_PATH = Path("feedback/feedback.json")
AVATARS = {"user": ":material/person:", "assistant": ":material/account_balance:"}
NOT_FOUND = (
    "Je n'ai pas trouvé d'information sur ce sujet dans les deux documents disponibles. "
    "Essayez une question sur le budget, la dette ou les orientations économiques du Sénégal."
)


@st.cache_resource(show_spinner="Chargement des documents…")
def load_index():
    collection = chromadb.PersistentClient(path=Config.CHROMA_PATH).get_collection(Config.COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])
    return collection, BM25Index(data["documents"], data["metadatas"])


def save_feedback(index: int):
    value = st.session_state.get(f"feedback_{index}")
    if value is None:
        return
    message = st.session_state.messages[index]
    FEEDBACK_PATH.parent.mkdir(exist_ok=True)
    try:
        entries = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        entries = []
    entries.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": message["question"],
        "answer_excerpt": message["content"][:200],
        "rating": "positive" if value else "negative",
    })
    FEEDBACK_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def show_evidence(index: int, message: dict):
    """Sources, graphe et avis sous une réponse."""
    graph = message["graph"]
    st.caption(f"Réponse préparée en {message['seconds']} s")
    labels = [f"Sources ({len(message['sources'])})"]
    if graph["triplets"]:
        labels.append(f"Graphe ({len(graph['triplets'])} relations)")
    tabs = st.tabs(labels)
    with tabs[0]:
        source_cards(message["sources"])
    if graph["triplets"]:
        with tabs[1]:
            st.caption("Relations transmises au modèle. Les entités de la question sont cerclées de noir.")
            G = load_graph(Config.GRAPH_PATH)
            legend()
            show_graph(from_triplets(G, graph["triplets"]), G, focus=graph["entities"], height=440)
    st.feedback("thumbs", key=f"feedback_{index}", on_change=save_feedback, args=(index,))


def answer(question: str):
    """Cherche, génère la réponse et l'ajoute à la conversation."""
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-7:-1]]
    start = time.perf_counter()

    with st.status("Recherche dans les documents…") as status:
        query = rewrite_query(question, history)
        if query != question:
            st.write(f"Question reformulée : {query}")
        graph = retrieve_graph(query, Config.GRAPH_PATH)
        st.write(f"Graphe : {len(graph['triplets'])} relations trouvées")
        sources = retrieve(query, collection, bm25_index)
        st.write(f"Documents : {len(sources)} passages retenus")
        status.update(label="Rédaction de la réponse…")

        if not sources:
            status.update(label="Aucun passage trouvé", state="complete")
            st.session_state.messages.append({"role": "assistant", "content": NOT_FOUND})
            return

        context = "\n\n".join(s["document"] for s in sources)
        relations = format_graph_context(graph)
        if relations:
            context += (
                "\n\n<KNOWLEDGE_GRAPH>\nRelations extraites des documents, en complément des passages :\n"
                f"{relations}\n</KNOWLEDGE_GRAPH>"
            )
        prompt = create_safe_prompt(
            user_query=question,
            context=context,
            system_role="assistant expert en analyse de documents officiels du Sénégal",
        )
    try:
        text = st.write_stream(generate_response_stream(prompt, Config.LLM_MODEL, history=history))
    except Exception:
        logger.exception("generation")
        status.update(label="Réponse interrompue", state="error")
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Le service de rédaction ne répond pas. Réessayez dans quelques instants.",
        })
        return
    seconds = f"{time.perf_counter() - start:.1f}".replace(".", ",")
    status.update(label="Réponse prête", state="complete")
    st.session_state.messages.append({
        "role": "assistant", "content": text, "question": question,
        "sources": sources, "graph": graph, "seconds": seconds,
    })


try:
    collection, bm25_index = load_index()
except Exception:
    logger.exception("index")
    st.error("L'index des documents est introuvable. Lancez `python scripts/index_documents.py`.")
    st.stop()

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    if messages and st.button("Nouvelle conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("**Documents**")
    st.markdown("- DPBEP 2026-2028\n- Stratégie de gestion de la dette 2026-2028")
    stats = get_graph_stats(Config.GRAPH_PATH)
    st.markdown("**Base de connaissances**")
    st.markdown(
        f"- {collection.count()} passages\n- {number(stats['nodes'])} entités\n- {number(stats['edges'])} relations\n"
        f"- Modèle : {Config.LLM_MODEL}"
    )

picked = None
if not messages:
    st.title("Interrogez le budget du Sénégal")
    st.markdown(
        "Posez une question en français. La réponse cite la page du document officiel "
        "et montre les relations utilisées."
    )
    for column, sample in zip(st.columns(len(Config.SAMPLE_QUESTIONS)), Config.SAMPLE_QUESTIONS):
        if column.button(sample, width="stretch"):
            picked = sample

for i, message in enumerate(messages):
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        if "sources" in message:
            show_evidence(i, message)

question = st.chat_input("Votre question sur le budget ou la dette") or picked
if question:
    clean, suspicious, _ = validate_and_warn_injection(question)
    messages.append({"role": "user", "content": clean})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(clean)
    small_talk, reply = detect_small_talk(clean)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        if small_talk:
            messages.append({"role": "assistant", "content": reply})
        else:
            if suspicious:
                logger.warning("injection suspecte")
                st.toast("Cette question contient des instructions inhabituelles. Elle est traitée comme une simple question.")
            answer(clean)
    st.rerun()
