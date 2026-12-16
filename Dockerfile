FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first for better layer caching
COPY pyproject.toml uv.lock* README.md ./
RUN uv sync --no-dev --no-install-project

COPY src ./src
COPY sample_data ./sample_data
RUN uv sync --no-dev

# Pre-download the default embedding model so containers start offline
RUN uv run python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000 8501 8765
CMD ["uvicorn", "talent_agent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
