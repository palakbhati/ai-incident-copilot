# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Cloud Run image, MiniLM baked in at build time, port from $PORT.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=src \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache \
    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 \
    PORT=8080

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model into FASTEMBED_CACHE_PATH now, so cold starts load it
# from the image instead of fetching it from Hugging Face.
RUN python -c "import os; from fastembed import TextEmbedding; TextEmbedding(model_name=os.environ['EMBEDDING_MODEL'])"

COPY src ./src

EXPOSE 8080
# Shell form so $PORT (set by Cloud Run) is expanded; exec so uvicorn gets SIGTERM.
CMD exec uvicorn copilot.api.main:app --host 0.0.0.0 --port "${PORT:-8080}"
