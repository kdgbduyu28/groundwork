# Groundwork API image.
#
#   docker build -t groundwork-api backend/
#   docker run -p 8000:8000 --env-file .env groundwork-api
#
# The ONNX embedding + reranker weights (~0.6GB) are downloaded at build time
# into the image, so a fresh container serves its first question without a
# multi-minute model download. Postgres (with pgvector) is external: point
# DATABASE_URL at it, then run the schema and ingest once (see DEPLOY.md).

FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    GROUNDWORK_MODEL_CACHE_DIR=/models
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first, so code edits don't bust the (large) dependency layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY schema.sql ./
RUN uv sync --frozen --no-dev

# Bake the model weights into the image.
RUN uv run --no-sync python -c "\
from groundwork.config import Settings; \
from groundwork.retrieval import HybridRetriever; \
HybridRetriever(Settings()).warmup()"

RUN useradd --create-home --uid 1000 app && chown -R app /app /models
USER app

EXPOSE 8000
# --proxy-headers: behind a load balancer, rate limits key on the visitor's IP.
CMD ["sh", "-c", "uv run --no-sync uvicorn groundwork.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
