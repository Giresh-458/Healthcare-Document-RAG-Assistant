FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt constraints.txt ./
# CPU-only PyTorch wheels (pulled in by sentence-transformers) avoid several GB
# of CUDA libraries that this CPU-only service never uses. constraints.txt pins
# every transitive dependency for reproducible builds.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt -c constraints.txt

RUN useradd --create-home --uid 10001 appuser

# Bake the embedding model into the image so containers start without
# downloading it from the Hugging Face Hub at first request. chown in the same
# layer, so the model files are not stored twice.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && chown -R appuser:appuser /app/.cache
# Use only the baked-in model at runtime: no Hub calls, no surprise updates.
ENV HF_HUB_OFFLINE=1

COPY --chown=appuser:appuser . .
RUN mkdir -p data/uploads data/chroma data/metrics \
    && chown -R appuser:appuser /app/data

USER appuser

# Persist uploads, the vector index and metrics across container restarts.
VOLUME ["/app/data"]

# Streamlit UI. The API listens on localhost inside the container unless
# BACKEND_HOST=0.0.0.0 is set (then also publish BACKEND_PORT, default 8000).
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('BACKEND_PORT', '8000'), timeout=4); urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT', '8501'), timeout=4)"

CMD ["python", "run.py"]
