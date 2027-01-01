FROM python:3.12-slim

RUN useradd --system --no-create-home --uid 10001 appuser

WORKDIR /app
COPY pyproject.toml LICENSE NOTICE README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

USER appuser

EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/healthz', timeout=2)"]

ENTRYPOINT ["converse-local", "serve", "--host", "0.0.0.0", "--port", "8787"]
