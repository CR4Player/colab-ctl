FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client curl ca-certificates tzdata \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      "fastapi>=0.110" "uvicorn>=0.29" "google-colab-cli==0.8.1" "keyrings.alt>=5"

WORKDIR /app
COPY app /app

RUN chmod +x /app/entrypoint.sh \
 && mkdir -p /data

EXPOSE 8099 8090 8091
ENTRYPOINT ["/app/entrypoint.sh"]
