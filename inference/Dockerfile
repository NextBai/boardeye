FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip && \
    ln -sf /usr/bin/python3.12 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY infer/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY infer/ ./infer/
COPY webapp/ ./webapp/

EXPOSE 5000
CMD ["python", "-m", "webapp.app"]
