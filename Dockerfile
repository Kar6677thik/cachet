# syntax=docker/dockerfile:1

# Base image pinned by digest; Dependabot proposes bumps.
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

# ---------------------------------------------------------------------------- build
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src

# dependencies first, so source edits don't invalidate this layer
COPY pyproject.toml uv.lock ./
COPY loadgen/pyproject.toml loadgen/pyproject.toml
RUN uv sync --locked --no-dev --no-install-project --no-install-workspace

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# ---------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin cachet
COPY --from=builder /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CACHET_LOG_JSON=true     CACHET_HOST=0.0.0.0
USER 10001
ENTRYPOINT ["cachet"]
CMD ["serve"]
