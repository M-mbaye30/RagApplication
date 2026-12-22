import json
from pathlib import Path

import pytest

from src.chromadb_compat import chromadb
from src.config import Config
from src.ingestion.chunking import chunk_table, chunk_text, is_table_row, split_blocks
from src.rag.hybrid_search import BM25Index, _tokenize
from src.rag.intent import detect_small_talk
from src.rag.llm import completion_params
from src.rag.retrieval import rerank_documents

ROOT = Path(__file__).resolve().parent.parent


def test_each_table_chunk_keeps_title_and_years():
    rows = [f"Ligne {i}    1 0{i:02d},5    2 000,0    3 000,0" for i in range(20)]
    lines = ["Tableau 4 : Équilibre", "      2026     2027     2028"] + rows
    table = split_blocks(lines)[0]
    chunks = chunk_table(table["title"], table["header"], table["rows"])
    assert len(chunks) == 3
    assert all("Tableau 4" in c and "2026 | 2027 | 2028" in c for c in chunks)


def test_detached_minus_signs_and_empty_cells():
    rows = [
        "Fonds de stabilisation     16,3     24,6      -     40,9",
        "Recettes     10,0     20,0     30,0     60,0",
        "Déficit budgétaire    -     1 156,3 -     756,0 -     813,4",
    ]
    text = "\n".join(chunk_table("", [], rows))
    assert "16,3 | 24,6 | - | 40,9" in text  # case vide conservée
    assert "-1 156,3 | -756,0 | -813,4" in text


def test_expense_rows_are_not_labelled_as_revenue():
    rows = ["I.RECETTES", "Impôts    1,0    2,0", "II.DEPENSES", "Salaires    3,0    4,0"]
    assert chunk_table("", [], rows)[1].startswith("II.DEPENSES")


def test_prose_is_not_a_table():
    assert not is_table_row("elles passent de   20 364,3   milliards FCFA   à   19 364,4   milliards")


def test_long_text_is_split():
    assert all(len(c) <= 900 for c in chunk_text("Une phrase assez courte. " * 200 + "x " * 2000))


def test_french_tokenizer():
    assert _tokenize("Quels sont les déficits budgétaires ?") == _tokenize("déficit budgétaire")


@pytest.mark.parametrize("question", [
    "C'est quoi le déficit budgétaire de 2026 ?",
    "Top 3 des dépenses en 2026",
])
def test_real_questions_are_not_small_talk(question):
    assert detect_small_talk(question)[0] is False


@pytest.mark.parametrize("message", ["Bonjour", "Merci !", "Qui es-tu ?"])
def test_small_talk(message):
    assert detect_small_talk(message)[0] is True


def test_llm_params_depend_on_model():
    assert "temperature" in completion_params("gpt-4o-mini", 10, 0.1)
    assert "temperature" not in completion_params("gpt-6-luna", 10, 0.1)


def test_reranker_failure_keeps_search_order():
    result = rerank_documents("q", ["a", "b", "c"], "http://127.0.0.1:9/rerank", top_k=2, timeout=1)
    assert [r["document"] for r in result] == ["a", "b"]


def test_keyword_search_finds_expected_passages():
    """Garde-fou : 26 questions, la bonne page doit être dans les 10 premiers résultats."""
    client = chromadb.PersistentClient(path=str(ROOT / Config.CHROMA_PATH))
    data = client.get_collection(Config.COLLECTION_NAME).get(include=["documents", "metadatas"])
    index = BM25Index(data["documents"], data["metadatas"])
    questions = json.loads((ROOT / "evaluation/questions.json").read_text(encoding="utf-8"))
    found = sum(
        any(
            r["metadata"]["source"] == q["source"] and r["metadata"]["page"] in q["pages"]
            and any(e in r["content"] for e in q["expected_any"])
            for r in index.search(q["question"], Config.RERANK_K)
        )
        for q in questions
    )
    assert found >= 25


def test_graph_merges_spellings_and_keeps_pages():
    from knowledge_graph.graph import build_graph

    triplets = [
        {"sujet": "Etat", "type_sujet": "ACTEUR", "relation": "CONCERNE", "objet": "dette", "type_objet": "CONCEPT"},
        {"sujet": "État", "type_sujet": "ACTEUR", "relation": "GERE", "objet": "Dette", "type_objet": "CONCEPT"},
    ]
    G = build_graph([{"metadata": {"source": "a.pdf", "page": 3}, "triplets": triplets}])
    assert "État" in G and len(G) == 2
    assert [(d["label"], d["page"]) for *_, d in G.edges(data=True)] == [("CONCERNE / GERE", 3)]


def test_graph_entities_match_whole_words():
    from src.rag.graph_retrieval import find_entities, load_graph

    G = load_graph(str(ROOT / "knowledge_graph/graph.json"))
    assert "FMI" in find_entities("Quel est le rôle du FMI ?", G)
    assert "État" not in find_entities("C'était comment en 2024 ?", G)


def test_graph_views_stay_connected_and_limited():
    import networkx as nx

    from src.rag.graph_retrieval import load_graph
    from src.ui.graph_view import around, overview

    G = load_graph(str(ROOT / "knowledge_graph/graph.json"))
    for H in (overview(G, 60), around(G, "FMI", 2, 60)):
        assert 1 < len(H) <= 60 and nx.is_weakly_connected(H)


def test_source_html_is_escaped():
    from src.ui.style import passage_html

    assert "<script>" not in passage_html("[doc, page 1]\n<script>alert(1)</script>")
