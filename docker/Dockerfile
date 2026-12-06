# Slim, torch-free image for a 512 MB host (Render free). Build from the repo root:
#   docker build -f docker/Dockerfile -t nl2sql .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /code

# runtime deps only (no torch, no scikit-learn); spaCy's model comes in as a pinned wheel
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /opt/fastembed && chown appuser:appuser /opt/fastembed

COPY app ./app
COPY schema ./schema
COPY models ./models
COPY data ./data

# bake the embedding model into the image (no download on a cold start). It runs as appuser
# into a folder appuser already owns: a later `chown -R` would copy all 90 MB into a new layer.
USER appuser
RUN python -c "from app.cache.embeddings import embed_one; embed_one('warm')"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT:-8000}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
