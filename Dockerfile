FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 ANONYMIZED_TELEMETRY=False

COPY requirements.txt .
# chroma-hnswlib 0.7.3 (requis par chromadb 0.4.22) n'a pas de wheel pour Python 3.12 :
# un compilateur C++ est nécessaire pour le construire depuis les sources.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
 && pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt \
 && apt-get purge -y --auto-remove build-essential \
 && rm -rf /var/lib/apt/lists/*

# Le modèle d'embedding est inclus dans l'image : aucun téléchargement au démarrage.
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py
ENV EMBEDDINGS_MODEL_PATH=/app/.cache/huggingface/multilingual-e5-small HF_HUB_OFFLINE=1

COPY . .

# Cloud Run fournit PORT (8080 par défaut).
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true"]
