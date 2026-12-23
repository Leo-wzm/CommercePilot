FROM node:24-alpine AS frontend
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json /web/
RUN npm ci
COPY frontend /web/
RUN npm run build

FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.3 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY pyproject.toml uv.lock README.md alembic.ini /app/
COPY alembic /app/alembic
COPY app /app/app
COPY eval /app/eval
COPY knowledge /app/knowledge
COPY --from=frontend /web/dist /app/frontend/dist
RUN uv sync --locked --no-dev --extra rerank \
    && mkdir -p /app/data/local /app/data/models \
    && chown -R appuser:appuser /app

USER appuser
ENV PATH="/app/.venv/bin:$PATH" HF_HOME="/app/data/models"
EXPOSE 8000
CMD ["uvicorn", "app.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
