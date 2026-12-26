FROM node:24-alpine AS frontend
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json /web/
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts /web/
COPY frontend/src /web/src
COPY frontend/public /web/public
RUN npm run build

FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.3 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

# Rebuild dependency layers only when package metadata or the lock changes.
ENV UV_LINK_MODE=copy
COPY pyproject.toml uv.lock /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra rerank --no-install-project
COPY README.md alembic.ini /app/
COPY alembic /app/alembic
COPY app /app/app
COPY knowledge /app/knowledge
COPY --from=frontend /web/dist /app/frontend/dist
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra rerank \
    && mkdir -p /app/data/local /app/data/models \
    && chown -R appuser:appuser /app/data

USER appuser
ENV PATH="/app/.venv/bin:$PATH" HF_HOME="/app/data/models"
EXPOSE 8000
CMD ["uvicorn", "app.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
