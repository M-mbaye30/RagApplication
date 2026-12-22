FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 ANONYMIZED_TELEMETRY=False

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Le modèle d'embedding est inclus dans l'image : aucun téléchargement au démarrage.
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py
ENV EMBEDDINGS_MODEL_PATH=/app/.cache/huggingface/multilingual-e5-small HF_HUB_OFFLINE=1

COPY . .

# Cloud Run fournit PORT (8080 par défaut).
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true"]
