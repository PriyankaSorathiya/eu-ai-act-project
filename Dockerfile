# Step 10: the Docker image for the API.
# Build:  docker build -t eu-law-rag-api .
# Usually you start it with docker compose (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# PyTorch for CPU only: much smaller than the normal (GPU) version
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt \
 && python -m spacy download en_core_web_sm \
 && python -m spacy download de_core_news_sm

COPY src ./src
# The law texts from Step 1 are in git; the chunks are made from them during the build
COPY data/processed/laws.jsonl ./data/processed/laws.jsonl
RUN python -m src.chunking

# For the cloud (Step 11) we put the AI models into the image, so the app does not
# download 2.8 GB every time it starts. Locally we keep them in a Docker volume instead.
ARG PRELOAD_MODELS=false
RUN if [ "$PRELOAD_MODELS" = "true" ]; then \
      python -c "from src.pipeline import embed_model, reranker; embed_model(); reranker()"; \
    fi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
