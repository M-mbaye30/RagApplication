"""Exploration du graphe de connaissances : entités et relations."""

import pandas as pd
import streamlit as st

from src.config import Config
from src.rag.graph_retrieval import load_graph
from src.ui.graph_view import TYPES, around, document_label, overview, relation_label, show_graph
from src.ui.style import legend, number

G = load_graph(Config.GRAPH_PATH)

st.title("Graphe de connaissances")
st.markdown(
    f"{number(G.number_of_nodes())} entités et {number(G.number_of_edges())} relations extraites des deux documents. "
    "Choisissez une entité pour voir ce qui l'entoure, ou cliquez sur un point pour lire ses relations."
)

entity_col, hops_col, size_col = st.columns([3, 1.4, 1.6], vertical_alignment="bottom")
entity = entity_col.selectbox(
    "Entité",
    sorted(G, key=lambda n: (-G.degree(n), n)),
    index=None,
    placeholder="Vue d'ensemble, ou cherchez : FMI, dette extérieure, PETROSEN…",
    format_func=lambda n: f"{n} ({G.degree(n)})",
    help="Entre parenthèses : le nombre de relations.",
)
hops = hops_col.segmented_control(
    "Profondeur", [1, 2], default=1, disabled=entity is None,
    format_func=lambda n: "Directe" if n == 1 else "2 sauts",
    help="« 2 sauts » montre aussi les voisins des voisins, comme le fait l'assistant.",
) or 1
limit = size_col.slider("Nombre maximum d'entités", 20, 150, 60, step=10)

types = st.pills(
    "Types d'entités", list(TYPES), default=list(TYPES), selection_mode="multi",
    format_func=lambda t: TYPES[t]["label"],
)
visible = G.subgraph([n for n, d in G.nodes(data=True) if d.get("type") in types or n == entity])

if not types and entity is None:
    st.info("Sélectionnez au moins un type d'entité pour afficher le graphe.")
    st.stop()

H = around(visible, entity, hops, limit) if entity else overview(visible, limit)

legend()
show_graph(H, G, focus=[entity] if entity else [])
st.caption(
    f"{H.number_of_nodes()} entités et {H.number_of_edges()} relations affichées. "
    "Glissez pour déplacer, Ctrl + molette pour zoomer."
)

st.subheader("Relations affichées")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Entité": u, "Relation": relation_label(d.get("label", "")), "Entité liée": v,
                "Document": document_label(d.get("source_doc", "")), "Page": d.get("page"),
            }
            for u, v, d in H.edges(data=True)
        ],
        columns=["Entité", "Relation", "Entité liée", "Document", "Page"],
    ),
    hide_index=True,
    width="stretch",
)
