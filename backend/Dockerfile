# Stage 1: Dependencies (cached layer)
FROM python:3.12-slim AS dependencies

# Install system dependencies for audio processing and compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch FIRST
RUN pip install --no-cache-dir \
    torch==2.5.0+cpu \
    torchaudio==2.5.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install ML packages that depend on torch (use --no-deps to avoid pulling CUDA torch)
RUN pip install --no-cache-dir --no-deps demucs==4.0.1
RUN pip install --no-cache-dir \
    diffq dora-search einops julius lameenc openunmix treetable

# Install transformers without pulling torch again
RUN pip install --no-cache-dir --no-deps transformers==4.46.0
RUN pip install --no-cache-dir \
    huggingface-hub "tokenizers>=0.20,<0.21" safetensors regex filelock packaging pyyaml

# Install remaining dependencies via pip (simpler than poetry for Docker)
RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    "uvicorn[standard]==0.32.0" \
    python-multipart==0.0.12 \
    pydantic==2.9.0 \
    librosa==0.10.2 \
    soundfile==0.12.1 \
    "numpy>=1.26.0,<2.0" \
    scipy==1.14.0 \
    requests==2.32.0 \
    tqdm==4.66.0

# Stage 2: Application
FROM dependencies AS application

WORKDIR /app

# Copy application code (this layer changes frequently)
COPY app/ ./app/

# Create cache directory for embeddings
RUN mkdir -p /app/cache

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
