FROM python:3.12-slim

ARG PIP_INDEX_URL=""
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL}

RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client curl ca-certificates tzdata \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      "fastapi>=0.110" "uvicorn>=0.29" "httpx>=0.27" "google-colab-cli==0.8.1" "keyrings.alt>=5"

WORKDIR /app
COPY app /app

RUN chmod +x /app/entrypoint.sh \
 && mkdir -p /data

EXPOSE 8099 8090 8091
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8099/api/health >/dev/null && curl -fsS http://127.0.0.1:8091/proxy/health >/dev/null || exit 1
ENTRYPOINT ["/app/entrypoint.sh"]
