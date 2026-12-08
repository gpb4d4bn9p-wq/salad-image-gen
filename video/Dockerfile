# SaladCloud container for the buena VIDEO line (Wan 2.2 I2V, 2026-12-08).
# ComfyUI (pinned v0.47.0) runs inside; server.py drives it over its
# local HTTP API. The image carries NO model files: the Wan 2.2 FP8
# weights (~39GB) are downloaded from HuggingFace at boot (Salad does
# not bill allocation/download time).
# Build: GitHub Actions (.github/workflows/build-video.yml in the
# salad-image-gen repo, context = this directory) -> GHCR
# ghcr.io/gpb4d4bn9p-wq/salad-video-gen:latest
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COMFY_DIR=/app/ComfyUI \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip git curl ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Torch stack for CUDA 12.4 (ComfyUI's own requirements are installed
# on top and may adjust versions).
RUN pip install --no-cache-dir torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu124

RUN git clone --depth 1 --branch v0.47.0 \
        https://github.com/Comfy-Org/ComfyUI.git /app/ComfyUI
WORKDIR /app/ComfyUI
RUN pip install --no-cache-dir -r requirements.txt

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .

# SaladCloud Job Queue worker (v0.7.0), same as the SDXL line.
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar -xzf /tmp/worker.tar.gz -C /usr/local/bin salad-http-job-queue-worker \
    && rm /tmp/worker.tar.gz && chmod +x /usr/local/bin/salad-http-job-queue-worker

COPY run.sh .
RUN chmod +x run.sh

EXPOSE 8000
CMD ["sh", "run.sh"]
