# SaladCloud container for the buena REDRAW line (2026-12-27).
# Same inference stack as the mainline Salad container (see
# requirements.txt) plus the GEN-017 ControlNet canny img2img pipe
# in server.py. The ControlNet weights are downloaded from HF at
# boot; the checkpoint and LoRAs likewise come from URLs.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf-cache \
    MODELS_DIR=/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .
RUN mkdir -p /models

# SaladCloud Job Queue worker (v0.7.0): polls the queue and POSTs each
# job's input to this app at the configured port/path (8000, "/").
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar -xzf /tmp/worker.tar.gz -C /usr/local/bin salad-http-job-queue-worker \
    && rm /tmp/worker.tar.gz && chmod +x /usr/local/bin/salad-http-job-queue-worker

COPY run.sh .
RUN chmod +x run.sh

# MODEL_URL: direct download URL of the base checkpoint (safetensors).
# MODEL_NAME: local filename to save it as.
ENV MODEL_URL="" MODEL_NAME="model.safetensors" PORT=8000
EXPOSE 8000
CMD ["sh", "run.sh"]
