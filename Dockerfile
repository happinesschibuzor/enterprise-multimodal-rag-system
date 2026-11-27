
FROM python:3.11-slim

# ==============================================================================
# ENVIRONMENT VARIABLES
# ==============================================================================

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SQLITE_DB_PATH=/app/data/enterprise_rag.sqlite3

# ==============================================================================
# WORKING DIRECTORY
# ==============================================================================

WORKDIR /app

# ==============================================================================
# SYSTEM DEPENDENCIES
# ==============================================================================

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PYTHON DEPENDENCIES
# ==============================================================================

COPY requirements.txt constraints.txt ./

# Install the pinned CPU-only PyTorch build from the official CPU index.
RUN pip install --no-cache-dir \
    --default-timeout=300 \
    --retries=10 \
    --index-url https://download.pytorch.org/whl/cpu \
    --constraint constraints.txt \
    torch

# Install the remaining application dependencies.
RUN pip install --no-cache-dir \
    --default-timeout=300 \
    --retries=10 \
    --constraint constraints.txt \
    -r requirements.txt

# ==============================================================================
# FINAL PYTORCH AND DEPENDENCY VERIFICATION
# ==============================================================================

RUN python -c "import torch; \
    print('===== FINAL PYTORCH VERIFICATION ====='); \
    print('PyTorch version:', torch.__version__); \
    print('CUDA version:', torch.version.cuda); \
    assert torch.version.cuda is None and torch.__version__.endswith('+cpu'), \
        'Expected CPU-only PyTorch, but a different build was installed!'"

RUN pip check

# ==============================================================================
# CREATE NON-ROOT APPLICATION USER
# ==============================================================================

RUN groupadd --system app \
    && useradd --system \
        --gid app \
        --home-dir /home/app \
        --create-home app \
    && mkdir -p /app/data \
    && chown -R app:app /app

# ==============================================================================
# COPY APPLICATION SOURCE CODE
# ==============================================================================

COPY --chown=app:app . .

# ==============================================================================
# SECURITY
# ==============================================================================

USER app

# ==============================================================================
# EXPOSE APPLICATION PORTS
# ==============================================================================

EXPOSE 8000 8501

# ==============================================================================
# START FASTAPI
# ==============================================================================

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
