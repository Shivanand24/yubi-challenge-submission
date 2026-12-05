FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install pinned uv binary matching local uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

# Install dependencies first for optimal layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and declarative policy
COPY policy/ ./policy/
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md ./

# Install project + dev/test deps only if needed, or run via .venv
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Non-root user for hardened runtime
RUN useradd --create-home --shell /bin/bash verifier \
    && mkdir -p /app/artifacts \
    && chown -R verifier:verifier /app

USER verifier

EXPOSE 8000

# Default command runs end-to-end sample + adversarial + invariant suite and exits 0
CMD ["python", "-m", "src.cli", "run-demo"]
