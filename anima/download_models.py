#!/usr/bin/env python3
"""Download the Anima model files into the ComfyUI model tree.

Runs once at container boot (from run.sh, before ComfyUI starts).
Files come from the official Hugging Face repo circlestone-labs/Anima
(split_files layout). Idempotent: a non-empty existing file is kept.

  diffusion_models/anima-turbo-v1.2b.safetensors  (~3.9 GB, required)
  diffusion_models/anima-base-v1.0.safetensors    (~3.9 GB, required)
  text_encoders/qwen_3_06b_base.safetensors       (~1.1 GB, required)
  vae/qwen_image_vae.safetensors                  (~0.24 GB, required)
"""
import os
import sys
import urllib.request

COMFY_DIR = os.environ.get("COMFY_DIR", "/opt/ComfyUI")
HF = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files"

FILES = [
    ("diffusion_models",
     "anima-turbo-v1.2b.safetensors"),
    ("diffusion_models",
     "anima-base-v1.0.safetensors"),
    ("text_encoders",
     "qwen_3_06b_base.safetensors"),
    ("vae",
     "qwen_image_vae.safetensors"),
]


def download(url: str, dest: str) -> None:
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        print(f"have {dest} ({os.path.getsize(dest)} bytes)", flush=True)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "buena-salad/1"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    os.replace(tmp, dest)
    print(f"downloaded {dest} ({total} bytes)", flush=True)


def main() -> None:
    for sub, name in FILES:
        url = f"{HF}/{sub}/{name}"
        dest = os.path.join(COMFY_DIR, "models", sub, name)
        try:
            download(url, dest)
        except Exception as e:
            print(f"FAILED {url}: {type(e).__name__}: {e}", flush=True)
            sys.exit(1)
    print("all model files present", flush=True)


if __name__ == "__main__":
    main()
