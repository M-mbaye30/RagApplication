"""Page de documentation du projet KNOW-SN RAG"""

from collections import Counter

import streamlit as st

from src.config import Config
from src.rag.graph_retrieval import load_graph

G = load_graph(Config.GRAPH_PATH)
TYPES = Counter(d.get("type") for _, d in G.nodes(data=True))

st.title("Documentation Technique")
st.markdown("### Système GraphRAG de Recherche Documentaire par IA")

st.markdown("---")

# Vue d'ensemble
st.header("Vue d'ensemble")
st.markdown("""
KNOW-SN RAG est un système intelligent de recherche et d'analyse documentaire qui utilise l'intelligence
artificielle pour interroger des documents officiels du Sénégal de manière conversationnelle.

Le système combine **deux sources de connaissance complémentaires** :
- Une **base vectorielle** (ChromaDB) pour la recherche sémantique sur les passages textuels
- Un **Graphe de Connaissances** (Knowledge Graph) pour capturer les relations structurelles entre entités

Cette architecture **GraphRAG** permet d'obtenir des réponses plus riches et plus précises, notamment
sur des questions complexes impliquant plusieurs concepts liés.
""")

# Architecture
st.header("Architecture du Système")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Pipeline de traitement")
    st.markdown("""
    **1. Reformulation de la requête**

    En mode multi-tour, la question est d'abord reformulée pour être autonome (sans dépendance à
    l'historique). Ex : "Et pour la dette ?" → "Quelle est la stratégie de gestion de la dette ?"

    **2a. Recherche hybride (vectorielle + BM25)**

    La question est transformée en vecteur (`multilingual-e5-small`) puis comparée aux chunks indexés
    dans ChromaDB. En parallèle, une recherche BM25 lexicale est effectuée. Les deux listes sont
    fusionnées par **Reciprocal Rank Fusion (RRF)**.

    **2b. GraphRAG — traversal 2 sauts**

    En parallèle, le système identifie les entités de la question présentes dans le graphe
    (ex : "DPBEP", "PIB", "dette") et remonte leur voisinage jusqu'à **2 sauts** pour récupérer
    les relations structurelles indirectes.

    **3. Fusion des contextes**

    Les passages vectoriels (top 5) et le contexte structurel du graphe sont combinés dans un
    prompt unique envoyé au LLM.

    **4. Génération en streaming**

    Le modèle OpenAI configuré génère la réponse en temps réel, en s'appuyant sur les deux sources.
    """)

with col2:
    st.subheader("Stack technique")
    st.markdown("""
    **Infrastructure backend**
    - Python 3.12 comme langage principal
    - FastAPI pour l'API REST
    - ChromaDB comme base de données vectorielle persistante
    - Sentence Transformers pour les embeddings
    - **NetworkX** pour la gestion du graphe de connaissances

    **Interface utilisateur**
    - Streamlit pour l'interface web
    - CSS personnalisé pour l'expérience visuelle

    **Intelligence artificielle**
    - OpenAI pour la génération de réponses
    - Sentence Transformers pour la compréhension sémantique
    - **GPT-4o-mini** pour l'extraction des triplets du graphe

    **Sécurité**
    - Détection automatique d'injection de prompt
    - Sanitisation systématique des entrées utilisateur
    - Prompts structurés en XML pour plus de robustesse
    """)

st.markdown("---")

# GraphRAG
st.header("Graphe de Connaissances (GraphRAG)")

st.markdown("""
Le graphe de connaissances est une représentation structurée des entités et relations extraites
des documents. Il complète la recherche vectorielle en apportant un raisonnement relationnel.
""")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Nœuds", G.number_of_nodes(), help="Entités extraites (ACTEUR, CONCEPT, STRATEGIE, DOCUMENT)")
with col2:
    st.metric("Relations", G.number_of_edges(), help="Triplets (sujet → relation → objet)")
with col3:
    st.metric("Chunks traités", "293", help="Passages ayant servi à l'extraction")
with col4:
    st.metric("Sauts (hops)", "2", help="Distance de traversal à chaque requête")

st.markdown(f"""
**Types d'entités extraites**

| Type | Nombre | Exemples |
|------|--------|---------|
| CONCEPT | {TYPES["CONCEPT"]} | Dette publique, PIB, Taux d'intérêt, Eurobond |
| ACTEUR | {TYPES["ACTEUR"]} | CNDP, DDP, UEMOA, FMI, BCEAO, PETROSEN |
| STRATEGIE | {TYPES["STRATEGIE"]} | SDMT, Agenda 2050, Stratégie de financement |
| DOCUMENT | {TYPES["DOCUMENT"]} | DPBEP, Loi de finances, SDMT 2026-2028 |

**Pourquoi 2 sauts ?**
""")

col1, col2, col3 = st.columns(3)
with col1:
    st.info("""
**1 saut — trop étroit**

`État → [définit] → Stratégie 3`
`État → [bénéficie] → FMI`

Seulement les voisins directs.
Insuffisant pour les questions complexes.
""")
with col2:
    st.success("""
**2 sauts — optimal**

`État → Stratégie 3 → Risque de change`
`État → Stratégie 3 → Financement domestique`

Capture les relations indirectes.
L'État *vise à réduire* le risque de change
via le financement domestique.
""")
with col3:
    st.error("""
**3+ sauts — trop de bruit**

Effet "boule de neige" :
des centaines de triplets remontés.

Le LLM se noie dans un
contexte non pertinent (*noisy context*).
""")

st.markdown("""
**Comment le graphe est construit**

1. Chaque chunk de document est envoyé à GPT-4o-mini avec un prompt d'extraction structuré
2. Le modèle retourne des triplets JSON : `{sujet, type_sujet, relation, objet, type_objet}`
3. Les triplets sont stockés dans `triplets.jsonl` (reprise automatique en cas d'interruption)
4. NetworkX fusionne les variantes d'écriture (« Etat », « État »), garde la page d'origine de chaque
   relation et exporte le graphe dans `graph.json`

À chaque requête, le graphe est chargé en mémoire une seule fois (cache module-level) puis
interrogé via `nx.single_source_shortest_path_length(G, seed_node, cutoff=2)`.
""")

st.markdown("---")

# Workflow
st.header("Workflow détaillé")

st.markdown("""
Voici le cheminement complet d'une question depuis sa saisie jusqu'à l'affichage de la réponse :

1. **Détection small talk** : Si la question est hors-sujet (salutation, etc.), réponse immédiate sans pipeline
2. **Validation de sécurité** : Détection d'injections de prompt, sanitisation
3. **Reformulation** : La question est rendue autonome si elle dépend de l'historique
4. **GraphRAG** : Entity matching + traversal 2-hops sur le graphe (JSON lookup, aucun appel API)
5. **Recherche hybride** : BM25 + recherche vectorielle → fusion RRF (top 15)
6. **Fusion contextes** : Passages vectoriels + triplets du graphe assemblés dans `<CONTEXT>`
7. **Génération** : Réponse en streaming
8. **Affichage sources** : Cartes sources vectorielles + carte GraphRAG repliable
""")

st.markdown("---")

# Métriques
st.header("Métriques du système")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Chunks indexés", "493")
    st.caption("Passages documentaires dans ChromaDB")
with col2:
    st.metric("Dimension embedding", "384")
    st.caption("Vecteurs multilingual-e5-small")
with col3:
    st.metric("Top K hybride", "15")
    st.caption("Passages par moteur, avant fusion")
with col4:
    st.metric("Top K final", "5")
    st.caption("Passages transmis au modèle")

st.markdown("---")

# Évaluation
st.header("Évaluation et performance")

st.markdown("""
La recherche est évaluée sur 26 questions en français (10 sur des tableaux, 16 sur du texte), dont la
page et la valeur attendues ont été relevées dans les PDF. On mesure si le bon passage figure parmi
ceux transmis au modèle de langage.
""")

col1, col2 = st.columns(2)
with col1:
    st.metric("Version initiale", "17 / 26", help="3 passages : MiniLM anglais, re-classement ms-marco")
with col2:
    st.metric("Version actuelle", "25 / 26", help="5 passages : tableaux structurés, BM25 français, E5 multilingue")

st.markdown("""
Avec 3 passages seulement, la version actuelle trouve 23 réponses sur 26. Ce jeu de questions est petit et
a servi à choisir la configuration : il mesure la recherche, pas la qualité rédactionnelle des réponses.
""")

st.markdown("---")

# Sécurité
st.header("Sécurité")

st.markdown("""
**Détection par patterns**

Le système surveille les entrées à la recherche de patterns d'attaque connus (injections de prompt,
obfuscation, encodage suspects) et alerte l'utilisateur en cas de comportement suspect.

**Sanitisation des inputs**

Toutes les entrées sont nettoyées avant traitement : limitation à 2 000 caractères, suppression
des caractères de contrôle, normalisation des espaces.

**Prompt engineering sécurisé**

Les prompts sont structurés avec des délimiteurs XML (`<CONTEXT>`, `<USER_QUERY>`, `<KNOWLEDGE_GRAPH>`)
qui séparent clairement les instructions des données, rendant difficile toute manipulation par injection.
""")

st.markdown("---")

st.header("À propos du projet")

st.markdown("""
**KNOW-SN RAG** — Système GraphRAG de Recherche Documentaire Intelligent

Développé pour faciliter l'accès aux documents officiels du Sénégal (DPBEP, stratégie de gestion
de la dette) en utilisant les dernières avancées en intelligence artificielle et en graphes de
connaissances.

**Technologies** : Python · Streamlit · ChromaDB · OpenAI · NetworkX · Sentence Transformers

**Année** : 2025-2026
""")
