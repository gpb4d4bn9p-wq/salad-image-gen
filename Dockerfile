# SaladCloud container for the buena SDXL line (v1, 2026-11-29).
# Same inference stack as the Modal app (see requirements.txt) so seeds
# and prompts behave the same. Build:
#   docker build -t buena-sdxl-salad:v1 .
# The image carries NO model files: the checkpoint and LoRAs are
# downloaded at boot / per job from URLs (Salad storage is ephemeral).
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

# MODEL_URL: direct download URL of the base checkpoint (safetensors).
# MODEL_NAME: local filename to save it as.
ENV MODEL_URL="" MODEL_NAME="model.safetensors" PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
