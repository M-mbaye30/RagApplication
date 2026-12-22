import json
import os
import time
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

# Charger les variables d'environnement (clé API OpenAI)
load_dotenv()

client = OpenAI()

CHUNKS_PATH = "../chunks.json"
OUTPUT_PATH = "triplets.jsonl"
MODEL = "gpt-4o-mini"

# Schema JSON imposé au modèle pour forcer une structure propre
EXTRACTION_PROMPT = """
Tu es un expert en analyse juridique et macroéconomique du Sénégal.
Ton objectif est d'extraire un Graphe de Connaissances (entités et relations) à partir du texte fourni.

Types de Nœuds (Entités) à extraire :
- ACTEUR (ex: CNDP, DDP, UEMOA, FMI, Etat du Sénégal, etc.)
- CONCEPT (ex: Dette intérieure, Eurobond, Risque de change, PIB, Taux d'intérêt, etc.)
- STRATEGIE (ex: Stratégie 1, Agenda national 2050, Développement du financement, etc.)
- DOCUMENT (ex: SDMT, DPBEP, loi, règlement, etc.)

Instructions :
1. Identifie les entités importantes dans le texte.
2. Identifie les relations sémantiques entre ces entités (ex: RECOMMANDE, VISE_A_REDUIRE, DEFINIT, CONCERNE).
3. Retourne UNIQUEMENT un format JSON suivant cette structure stricte :
{
  "triplets": [
    {
      "sujet": "Nom de l'entité",
      "type_sujet": "ACTEUR|CONCEPT|STRATEGIE|DOCUMENT",
      "relation": "Verbe/Relation",
      "objet": "Nom de l'entité cible",
      "type_objet": "ACTEUR|CONCEPT|STRATEGIE|DOCUMENT"
    }
  ]
}
S'il n'y a rien de pertinent, retourne {"triplets": []}.
Ne rajoute aucun texte avant ou après le JSON.
"""

def extract_triplets_from_chunk(content: str) -> list:
    """Demande au LLM d'extraire les triplets à partir d'un chunk de texte."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": f"Texte à analyser :\n\n{content}"}
            ],
            response_format={ "type": "json_object" },
            temperature=0.0, # Température à 0 pour un résultat déterministe
            max_tokens=800
        )
        
        result_str = response.choices[0].message.content
        data = json.loads(result_str)
        return data.get("triplets", [])
    except Exception as e:
        print(f"\nErreur d'extraction : {e}")
        return []

def main():
    chunk_file = Path(CHUNKS_PATH)
    if not chunk_file.exists():
        print(f"Erreur : Le fichier {CHUNKS_PATH} n'existe pas.")
        return

    with open(chunk_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    print(f"Chargement de {len(chunks)} chunks depuis {CHUNKS_PATH}.")
    print(f"Début de l'extraction (Sauvegarde incrémentale dans {OUTPUT_PATH})...")

    # On utilise le mode 'a' (append) pour ajouter au fur et à mesure. 
    # Ainsi, si ça plante, on ne perd pas tout (JSONL : 1 json valide par ligne)
    # Vérification des chunks déjà traités pour pouvoir reprendre
    processed_indices = set()
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    processed_indices.add(record.get('chunk_index_global'))
                except:
                    pass
        print(f"Reprise : {len(processed_indices)} chunks déjà traités ignorés.")

    # Ouverture en mode append
    with open(OUTPUT_PATH, 'a', encoding='utf-8') as out_file:
        for idx, chunk in enumerate(tqdm(chunks, desc="Extraction GraphRAG")):
            if idx in processed_indices:
                continue

            content = chunk.get('content', '')
            if len(content.strip()) < 50: # Ignorer les trop petits chunks
                continue

            triplets = extract_triplets_from_chunk(content)
            
            if triplets:
                # On sauvegarde avec la trace d'origine pour pouvoir relier le graphe au document original
                record = {
                    "chunk_index_global": idx,
                    "metadata": chunk.get("metadata", {}),
                    "triplets": triplets
                }
                out_file.write(json.dumps(record, ensure_ascii=False) + '\n')
                out_file.flush() # Forcer l'écriture immédiate sur le disque
            
            # Petit délai pour éviter le Rate Limiting d'OpenAI (HTTP 429) selon le tier du compte
            time.sleep(0.5)

    print("\nExtraction terminée avec succès !")

if __name__ == "__main__":
    main()
