FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxrender1 \
    libx11-6 \
    libfontconfig1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
RUN chown user:user /app
USER user

ENV HOME=/home/user \
    PORT=8000 \
    PATH="/app/.venv/bin:$PATH"

COPY --chown=user:user pyproject.toml uv.lock README.md ./
COPY --chown=user:user src ./src

RUN uv sync --frozen --no-dev --extra step

EXPOSE 8000
CMD ["sh", "-c", "pocketer --host 0.0.0.0 --port ${PORT}"]
