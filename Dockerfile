# STAGE 1: Constructor
FROM python_base:latest AS builder
COPY ./src/pyproject.toml ./src/uv.lock ./

RUN uv sync --no-cache

# STAGE 2: Runtime
FROM python:3.12-slim-bookworm
WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY --from=builder /app/.venv /app/.venv
COPY src/ .

# 3. Configuramos los PATHs para que encuentre UV y los paquetes de Python
ENV PATH="/app/.venv/bin:/bin:$PATH"

# Evitamos que UV intente descargar cosas si ya están en el venv
ENV UV_PROJECT_ENVIRONMENT=/app/.venv
ENV TRANSFORMERS_CACHE=/app/knowledge/models