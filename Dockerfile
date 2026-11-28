# Template - not built while making this repo (no Docker on the build machine).
# Build:  docker build -t llm-router .
# Run:    docker run -p 8000:8000 -e ROUTER_PROVIDER=anthropic -e ANTHROPIC_API_KEY=... llm-router
# (For the local Qwen models, install ".[local]" instead and give the container ~16 GB RAM.)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[anthropic,openai]"

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "llmrouter.api:app", "--host", "0.0.0.0", "--port", "8000"]
