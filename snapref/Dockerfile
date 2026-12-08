# SaladCloud container for the SnapRef Moss test line (2026-12-08).
# ComfyUI v0.47.4 (the SnapRef card's tested range) + ComfyUI-SnapRef-Moss
# node + SnapRef adapter weights baked in. The MOSS-Image model files
# (~40GB with the int8 TE fallback) are downloaded at boot from
# Comfy-Org/MOSS-Image on HF; Salad storage is ephemeral.
FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HOME=/models/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone --depth 1 --branch v0.47.4 \
        https://github.com/comfyanonymous/ComfyUI.git ComfyUI
# v6: align the whole stack on CUDA 13. comfy-kitchen's prebuilt CUDA
# wheel requires a CUDA 13.0+ runtime (its PyPI page says so), but the
# v1-v4 images paired it with a CUDA 12.8 base and an unpinned torch;
# its backend registration then aborted at import (munmap_chunk():
# invalid pointer inside torch.cuda.is_available) on every Salad node.
# v5's workaround (uninstall comfy-kitchen) failed too: ComfyUI
# v0.47.4's memory_management imports `ck` from comfy.quant_ops
# unconditionally, so comfy-kitchen is effectively mandatory.
# Fix: CUDA 13 base + torch pinned to the ComfyUI-recommended
# 2.9.1+cu130 combo, installed BEFORE ComfyUI's requirements (which
# leave torch unpinned) so the resolver keeps it.
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 \
        torchaudio==2.9.1 \
        --index-url https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir -r ComfyUI/requirements.txt

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# SnapRef Moss PRE1: node + adapter weights from the HF repo.
RUN python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='0ppxnhximxr/SnapRef-Moss-PRE1', \
local_dir='/tmp/snapref', \
allow_patterns=['comfyui/ComfyUI-SnapRef-Moss/**', \
'snapref_moss_v1_pre1.safetensors'])" \
    && cp -r /tmp/snapref/comfyui/ComfyUI-SnapRef-Moss ComfyUI/custom_nodes/ \
    && mkdir -p ComfyUI/models/snapref_moss \
    && cp /tmp/snapref/snapref_moss_v1_pre1.safetensors \
          ComfyUI/models/snapref_moss/ \
    && rm -rf /tmp/snapref

COPY comfy_server.py .
RUN mkdir -p /models ComfyUI/models/diffusion_models \
        ComfyUI/models/text_encoders ComfyUI/models/vae

# SaladCloud Job Queue worker (v0.7.0), same as the SDXL line.
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar -xzf /tmp/worker.tar.gz -C /usr/local/bin salad-http-job-queue-worker \
    && rm /tmp/worker.tar.gz && chmod +x /usr/local/bin/salad-http-job-queue-worker

COPY run.sh .
RUN chmod +x run.sh

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "run.sh"]
