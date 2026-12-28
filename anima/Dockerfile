# SaladCloud container for the buena ANIMA taste-test line (2026-12-28).
# Anima is a Cosmos-Predict2-derived DiT + Qwen3 text encoder, so the
# official execution path is ComfyUI (native support) — unlike the
# diffusers SDXL lines. This image therefore carries:
#   - ComfyUI v0.50.0 (pinned) at /opt/ComfyUI, run headless on :8188
#   - a FastAPI shim (server.py) on :8000 translating Salad queue jobs
#     into ComfyUI API workflows (see server.py header)
# Model files are NOT baked in; download_models.py fetches them from
# the official HF repo at boot (same pattern as the other lines).
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COMFY_DIR=/opt/ComfyUI \
    COMFY_LOG=/tmp/comfy.log \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Torch stack for ComfyUI v0.50 (cu126 wheels).
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1

RUN git clone --depth 1 --branch v0.50.0 \
        https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI
RUN pip install --no-cache-dir -r /opt/ComfyUI/requirements.txt

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake in two Anima character LoRAs. The files live in the repo as
# 8 MiB chunks under anima/assets/ (GitHub release-asset upload was
# unavailable in the build session; chunks via the Git Data API were
# the working route). Assemble and verify sizes:
#   anima_buena_vista_ver1.0.safetensors  46,012,799 bytes
#     (guppis49889, Civitai 547941 anima_v1.0, sha256 f6d90253…)
#   victoirepisa_anima_v1.safetensors     91,866,584 bytes
#     (ayasesuki, Civitai 2413052 Anima, sha256 b2974802…)
#   anima_admire_groove_ver1.0.safetensors  23,050,360 bytes
#     (guppis49889, Civitai 1896472 anima_v1.0, sha256 6d20d3ee…;
#      added 2026-12-28 for the duo separation test)
COPY assets/ /tmp/lora-assets/
RUN mkdir -p /opt/ComfyUI/models/loras \
    && cat /tmp/lora-assets/anima_buena_vista_ver1.0.safetensors.part* \
        > /opt/ComfyUI/models/loras/anima_buena_vista_ver1.0.safetensors \
    && cat /tmp/lora-assets/victoirepisa_anima_v1.safetensors.part* \
        > /opt/ComfyUI/models/loras/victoirepisa_anima_v1.safetensors \
    && cat /tmp/lora-assets/anima_admire_groove_ver1.0.safetensors.part* \
        > /opt/ComfyUI/models/loras/anima_admire_groove_ver1.0.safetensors \
    && rm -rf /tmp/lora-assets \
    && test "$(stat -c %s /opt/ComfyUI/models/loras/anima_buena_vista_ver1.0.safetensors)" \
        = "46012799" \
    && test "$(stat -c %s /opt/ComfyUI/models/loras/victoirepisa_anima_v1.safetensors)" \
        = "91866584" \
    && test "$(stat -c %s /opt/ComfyUI/models/loras/anima_admire_groove_ver1.0.safetensors)" \
        = "23050360"

COPY server.py download_models.py run.sh ./
RUN chmod +x run.sh

# SaladCloud Job Queue worker (v0.7.0): polls the queue and POSTs each
# job's input to this app at the configured port/path (8000, "/").
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar -xzf /tmp/worker.tar.gz -C /usr/local/bin salad-http-job-queue-worker \
    && rm /tmp/worker.tar.gz && chmod +x /usr/local/bin/salad-http-job-queue-worker

EXPOSE 8000
CMD ["sh", "run.sh"]
