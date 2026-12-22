#!/usr/bin/env python3
"""Reconstruit chunks.json et l'index ChromaDB à partir des PDF.

Usage : python scripts/index_documents.py   (nécessite pdftotext : paquet poppler-utils)
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chromadb_compat import chromadb  # noqa: E402
from src.config import Config  # noqa: E402
from src.ingestion.chunking import chunk_pdf  # noqa: E402
from src.rag.embeddings import LOCAL_MODEL_PATH, embed_passages  # noqa: E402

DOCUMENTS = {
    "DPBEP-2026-2028.pdf": "DPBEP 2026-2028",
    "strategie-de-gestion-de-la-dette-a-moyen-terme-2026-2028.pdf":
        "Stratégie de gestion de la dette 2026-2028",
}


def main():
    chunks = [
        chunk
        for filename, label in DOCUMENTS.items()
        for chunk in chunk_pdf(ROOT / "data/documents_pdf" / filename, label)
    ]
    texts = [c.content for c in chunks]
    vectors = embed_passages(texts)

    client = chromadb.PersistentClient(path=str(ROOT / Config.CHROMA_PATH))
    if Config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(Config.COLLECTION_NAME)
    collection = client.create_collection(
        Config.COLLECTION_NAME,
        # ef élevé : recherche quasi exacte, donc résultats stables, sans coût pour ~500 passages
        metadata={
            "hnsw:space": "cosine",
            "hnsw:construction_ef": 500,
            "hnsw:search_ef": 500,
            "embedding_model": Path(LOCAL_MODEL_PATH).name,
        },
    )
    collection.add(
        ids=[f"{c.metadata['source']}-p{c.metadata['page']}-{c.metadata['chunk_index']}" for c in chunks],
        documents=texts,
        embeddings=vectors,
        metadatas=[c.metadata for c in chunks],
    )
    (ROOT / "chunks.json").write_text(
        json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"{len(chunks)} passages indexés avec {Path(LOCAL_MODEL_PATH).name}")


if __name__ == "__main__":
    main()
