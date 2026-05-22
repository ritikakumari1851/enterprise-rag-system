# ==============================================================================
# Multi-stage production-grade Dockerfile for Enterprise RAG System
# ==============================================================================

# Use official, stable Python slim base image
FROM python:3.11-slim as builder

# Set shell and standard non-root environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system dependencies needed for compiling binary packages if necessary
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definition
COPY requirements.txt .

# Create wheelhouse or install directly to site-packages
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Final production stage
FROM python:3.11-slim

WORKDIR /app

# Copy installed dependencies from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Install runtime system packages (curl is used for Docker healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create application folders and assign standard permissions
RUN mkdir -p /app/documents /app/chroma_db

# Pre-download the HuggingFace Embeddings model to local cache during Docker Build.
# This prevents network latency and cold-starts when the first API query is triggered.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy application code base
COPY app/ /app/app/

# Expose FastAPI server port
EXPOSE 8000

# Docker Healthcheck to verify the server state
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI server using highly optimized Uvicorn parameters
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
