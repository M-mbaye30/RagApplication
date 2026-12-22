#!/usr/bin/env python3
"""
Script pour pré-télécharger les modèles Hugging Face.
À exécuter lors de la construction du conteneur Docker.
"""

import os
import sys
from pathlib import Path

# Configurer les chemins de cache Hugging Face AVANT les imports
cache_dir = Path("/app/.cache/huggingface")
cache_dir.mkdir(parents=True, exist_ok=True)

os.environ['TRANSFORMERS_CACHE'] = str(cache_dir)
os.environ['HF_HOME'] = str(cache_dir)
os.environ['TORCH_HOME'] = str(cache_dir / "torch")
os.environ['HF_HUB_OFFLINE'] = "0"  # Permettre le téléchargement

# Import APRÈS configuration des variables d'env
from sentence_transformers import SentenceTransformer

print("📥 Téléchargement des modèles Hugging Face...")
print(f"📁 Répertoire de cache: {cache_dir}")

try:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    local_model_path = cache_dir / "all-MiniLM-L6-v2"
    print(f"⏳ Téléchargement de {model_name}...")

    model = SentenceTransformer(model_name, device="cpu")

    # Sauvegarder en local pour un chargement offline garanti
    model.save(str(local_model_path))
    print(f"💾 Modèle sauvegardé dans {local_model_path}")

    # Vérifier que le chargement local fonctionne
    model_local = SentenceTransformer(str(local_model_path), device="cpu")
    test_embedding = model_local.encode("test")
    print(f"✅ Chargement local vérifié: {len(test_embedding)} dimensions")

    print("\n✨ Modèle prêt pour le mode offline!")
    sys.exit(0)

except Exception as e:
    print(f"❌ Erreur lors du téléchargement: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)
