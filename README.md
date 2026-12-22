# KNOW-SN RAG

Assistant qui répond en français aux questions sur les documents budgétaires officiels du Sénégal, en citant le document et la page.

**[Tester la démo en ligne](https://know-sn-rag-861961046598.europe-west1.run.app/)**

Documents couverts : DPBEP 2026-2028 (85 pages) et stratégie de gestion de la dette à moyen terme 2026-2028.

## Fonctionnement

```mermaid
graph LR
    Q[Question] --> R[Reformulation si question de suivi]
    R --> V[Recherche vectorielle<br/>multilingual-e5-small]
    R --> B[BM25 français]
    R --> G[Graphe de connaissances<br/>voisinage à 2 sauts]
    V --> F[Fusion RRF]
    B --> F
    F --> L[LLM OpenAI]
    G --> L
    L --> A[Réponse et sources]
```

- **Tableaux** : chaque morceau de tableau répète son titre, ses années et sa rubrique. Sans cela, une ligne comme « Déficit budgétaire -1 156,3 -756,0 -813,4 » ne dit plus à quelle année correspond chaque montant.
- **BM25 français** : accents, mots vides et pluriels simples sont normalisés.
- **Graphe** : 1 453 entités et 1 176 relations extraites par LLM, interrogées avec NetworkX. Chaque relation renvoie à la page du document.
- **Sécurité** : détection d'injections de prompt, nettoyage des entrées, séparation des données et des instructions.

## Interface

**Assistant** : réponse, passages sources (les tableaux restent lisibles) et graphe des relations transmises au modèle. Les entités de la question sont cerclées de noir.

![Assistant : réponse sourcée et graphe des relations transmises au modèle](docs/capture-assistant.png)

**Graphe de connaissances** : vue d'ensemble, recherche d'une entité, voisinage à 1 ou 2 sauts, filtre par type, détail des relations avec leur page.

![Graphe de connaissances : vue d'ensemble](docs/graphe.png)

![Graphe de connaissances centré sur PETROSEN, avec le détail de ses relations et leur page](docs/capture-graphe-petrosen.png)

## Évaluation de la recherche

26 questions en français (10 sur des tableaux, 16 sur du texte), avec la page et la valeur attendues relevées dans les PDF. Rappel@k : le bon passage figure parmi les k premiers.

| Configuration | @1 | @3 | @5 | MRR |
|---|---|---|---|---|
| Version initiale : MiniLM anglais, re-classement ms-marco | 8 | 17 | 18 | 0,48 |
| Nouveau découpage, BM25 français, MiniLM | 7 | 11 | 20 | 0,44 |
| Idem, avec re-classement multilingue (mmarco-mMiniLMv2) | 14 | 22 | 23 | 0,70 |
| **Nouveau découpage, BM25 français, multilingual-e5-small** | **16** | **23** | **25** | **0,76** |
| Idem, avec re-classement multilingue (mmarco-mMiniLMv2) | 14 | 21 | 22 | 0,69 |

La version initiale transmettait 3 passages au LLM, la version actuelle en transmet 5. Avec E5, le re-classement dégrade les résultats : il est désactivé par défaut.

**Limites.** Le jeu de questions est petit et a servi à choisir la configuration. Il mesure la recherche, pas les réponses générées. L'apport du graphe n'est pas encore mesuré. Plusieurs tableaux du document sur la dette sont des images et ne sont pas lus.

```bash
python evaluation/evaluate_retrieval.py
```

## Historique du projet

| Date | Étape |
|---|---|
| Juillet 2025 | Première version : moteur RAG local avec ChromaDB et Llama 3.2 |
| Août 2025 | Version avec agent : LangChain, OpenAI et recherche web |
| Novembre 2025 | KNOW-SN RAG : nouvel index, re-classement |
| Avril 2026 | Recherche hybride, GraphRAG, API REST, déploiement sur Cloud Run |
| Décembre 2026 | Découpage des tableaux, modèle multilingue, évaluation, tests |

Les versions de 2025 sont dans l'historique Git. Le code de novembre 2025 et d'avril 2026, développé hors de ce dépôt, y a été ajouté en décembre 2026 depuis l'image Cloud Run ; ses dates sont celles des fichiers de l'image.

## Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env        # puis renseigner OPENAI_API_KEY
streamlit run app.py
```

Avec Docker :

```bash
docker build -t know-sn-rag .
docker run -p 8080:8080 --env-file .env know-sn-rag
```

Pour reconstruire l'index après un changement de document (nécessite `poppler-utils`) : `python scripts/index_documents.py`.
Tests : `pip install pytest && pytest`.

## Organisation

| Chemin | Rôle |
|---|---|
| `app.py`, `views/`, `src/ui/` | Interface Streamlit et affichage du graphe |
| `src/api.py` | API REST FastAPI |
| `src/ingestion/` | Découpage des PDF |
| `src/rag/` | Recherche, graphe, reformulation, génération |
| `evaluation/` | Questions et mesure de la recherche |
| `knowledge_graph/` | Extraction et graphe de connaissances |
