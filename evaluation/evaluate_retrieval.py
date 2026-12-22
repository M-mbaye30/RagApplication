#!/usr/bin/env python3
"""Mesure si le bon passage est retrouvé, pour chaque question de questions.json.

Usage : python evaluation/evaluate_retrieval.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chromadb_compat import chromadb  # noqa: E402
from src.config import Config  # noqa: E402
from src.rag.hybrid_search import BM25Index  # noqa: E402
from src.rag.search import retrieve  # noqa: E402


def is_expected(question: dict, content: str, metadata: dict) -> bool:
    text = re.sub(r"\s+", " ", content)
    return (
        metadata["source"] == question["source"]
        and metadata["page"] in question["pages"]
        and any(value in text for value in question["expected_any"])
    )


def main():
    collection = chromadb.PersistentClient(path=str(ROOT / Config.CHROMA_PATH)).get_collection(
        Config.COLLECTION_NAME
    )
    data = collection.get(include=["documents", "metadatas"])
    index = BM25Index(data["documents"], data["metadatas"])
    questions = json.loads((ROOT / "evaluation/questions.json").read_text(encoding="utf-8"))

    ranks = []
    for q in questions:
        results = retrieve(q["question"], collection, index)
        rank = next(
            (i for i, r in enumerate(results, 1) if is_expected(q, r["document"], r["metadata"])), 0
        )
        ranks.append(rank)
        print(f"{'rang ' + str(rank) if rank else 'ABSENT':8} {q['question']}")
    total = len(questions)
    for k in (1, 3, Config.CONTEXT_K):
        print(f"Rappel@{k} : {sum(0 < r <= k for r in ranks)}/{total}")
    print(f"MRR : {sum(1 / r for r in ranks if r) / total:.2f}")


if __name__ == "__main__":
    main()
