# The live dashboard. `docker compose up` builds this, prepares the data once and starts it.
# The full Python image, not "slim": it already has the OpenMP library LightGBM needs.
FROM python:3.12

RUN pip install --no-cache-dir uv

WORKDIR /app
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

# Packages first: this slow layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY configs configs
COPY src src
RUN uv sync --frozen --no-dev

EXPOSE 8000
CMD ["sh", "-c", "signalforge prepare && signalforge serve --host 0.0.0.0"]
