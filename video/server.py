"""SaladCloud inference server for the buena VIDEO line (2026-12-08).

Wraps a local ComfyUI (Wan 2.2 I2V-A14B FP8 + Lightx2v 4-step LoRAs).

Boot sequence:
  1. Download the model files (~39GB) from HuggingFace into
     ComfyUI/models/* (skipped for files already present).
  2. Launch ComfyUI on 127.0.0.1:8188 and wait for /system_stats.

Endpoints:
  GET  /health   -> {"status": ..., "model_loaded": bool}
  POST /generate -> job JSON; returns mp4 bytes, or JSON when the job
                    carries output_put_url (mp4 is PUT there instead)
  POST /         -> Salad Job Queue entry point: job JSON in, JSON out
                    ({"ok": true, "mp4_b64": ...} or the PUT receipt;
                    generation errors come back as {"ok": false, ...}
                    so the failure text survives the queue)

Job fields:
  image_b64       keyframe PNG/JPEG, base64 (required)
  prompt          positive motion prompt
  negative_prompt negative prompt
  seed            int
  width/height    frame size (default 480x704)
  length          frames (default 81 = ~5s at 16fps)
  fps             default 16
  workflow        optional full ComfyUI API workflow (dict); when
                  given it is submitted verbatim (the keyframe is
                  still written to input/keyframe.png first)
  output_put_url  optional presigned PUT URL for the mp4
"""
import base64
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

COMFY_DIR = os.environ.get("COMFY_DIR", "/app/ComfyUI")
COMFY_URL = "http://127.0.0.1:8188"
PORT = int(os.environ.get("PORT", "8000"))

HF22 = ("https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
        "/resolve/main/split_files")
HF21 = ("https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_Repackaged"
        "/resolve/main/split_files")
# (url, subdir under ComfyUI/models, filename)
MODELS = [
    (f"{HF22}/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
     "diffusion_models", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"),
    (f"{HF22}/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
     "diffusion_models", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"),
    (f"{HF22}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
     "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"),
    (f"{HF22}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
     "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"),
    (f"{HF22}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    (f"{HF22}/vae/wan_2.1_vae.safetensors", "vae", "wan_2.1_vae.safetensors"),
    (f"{HF21}/clip_vision/clip_vision_h.safetensors",
     "clip_vision", "clip_vision_h.safetensors"),
]

app = FastAPI(title="buena-video-salad")
_state = {"status": "booting"}
_gen_lock = threading.Lock()


class VideoJob(BaseModel):
    image_b64: str
    prompt: str
    negative_prompt: str = ""
    seed: int = 0
    width: int = 480
    height: int = 704
    length: int = 81
    fps: int = 16
    workflow: dict | None = None
    output_put_url: str = ""


def _download(url: str, dest: str) -> None:
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "buena-salad/1"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def _boot() -> None:
    try:
        _state["status"] = "downloading_models"
        for url, sub, name in MODELS:
            _download(url, os.path.join(COMFY_DIR, "models", sub, name))
        _state["status"] = "starting_comfy"
        subprocess.Popen(
            [sys.executable, "main.py", "--listen", "127.0.0.1",
             "--port", "8188", "--disable-auto-launch"],
            cwd=COMFY_DIR, stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT)
        deadline = time.time() + 1800
        while time.time() < deadline:
            try:
                r = requests.get(f"{COMFY_URL}/system_stats", timeout=5)
                if r.status_code == 200:
                    _state["status"] = "ready"
                    return
            except requests.RequestException:
                pass
            time.sleep(5)
        _state["status"] = "boot_error: comfyui did not come up in 30min"
    except Exception as e:
        _state["status"] = f"boot_error: {e}"


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_boot, daemon=True).start()


@app.get("/health")
def health():
    return {"status": _state["status"],
            "model_loaded": _state["status"] == "ready"}


def _workflow(job: VideoJob, prefix: str) -> dict:
    """Wan 2.2 I2V FP8 + Lightx2v 4 steps (2 high-noise + 2 low-noise)."""
    pos, neg = job.prompt, job.negative_prompt
    return {
        "1": {"class_type": "LoadImage",
              "inputs": {"image": "keyframe.png"}},
        "2": {"class_type": "CLIPVisionLoader",
              "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "3": {"class_type": "CLIPVisionEncode",
              "inputs": {"clip_vision": ["2", 0], "image": ["1", 0],
                         "crop": "center"}},
        "4": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan", "device": "default"}},
        "5": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["4", 0], "text": pos}},
        "6": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["4", 0], "text": neg}},
        "7": {"class_type": "VAELoader",
              "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "8": {"class_type": "WanImageToVideo",
              "inputs": {"positive": ["5", 0], "negative": ["6", 0],
                         "vae": ["7", 0], "width": job.width,
                         "height": job.height, "length": job.length,
                         "batch_size": 1,
                         "clip_vision_output": ["3", 0],
                         "start_image": ["1", 0]}},
        "9": {"class_type": "UNETLoader",
              "inputs": {"unet_name":
                         "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                         "weight_dtype": "default"}},
        "10": {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["9", 0],
                          "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                          "strength_model": 1.0}},
        "11": {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["10", 0], "shift": 5.0}},
        "12": {"class_type": "UNETLoader",
               "inputs": {"unet_name":
                          "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                          "weight_dtype": "default"}},
        "13": {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["12", 0],
                          "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                          "strength_model": 1.0}},
        "14": {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["13", 0], "shift": 5.0}},
        "15": {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["11", 0], "add_noise": "enable",
                          "noise_seed": job.seed, "steps": 4, "cfg": 1.0,
                          "sampler_name": "euler", "scheduler": "simple",
                          "positive": ["8", 0], "negative": ["8", 1],
                          "latent_image": ["8", 2], "start_at_step": 0,
                          "end_at_step": 2,
                          "return_with_leftover_noise": "enable"}},
        "16": {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["14", 0], "add_noise": "disable",
                          "noise_seed": job.seed, "steps": 4, "cfg": 1.0,
                          "sampler_name": "euler", "scheduler": "simple",
                          "positive": ["8", 0], "negative": ["8", 1],
                          "latent_image": ["15", 0], "start_at_step": 2,
                          "end_at_step": 4,
                          "return_with_leftover_noise": "disable"}},
        "17": {"class_type": "VAEDecode",
               "inputs": {"samples": ["16", 0], "vae": ["7", 0]}},
        "18": {"class_type": "CreateVideo",
               "inputs": {"images": ["17", 0], "fps": float(job.fps)}},
        "19": {"class_type": "SaveVideo",
               "inputs": {"video": ["18", 0], "filename_prefix": prefix,
                          "format": "mp4", "codec": "h264"}},
    }


def _generate(job: VideoJob) -> bytes:
    if _state["status"] != "ready":
        raise HTTPException(503, f"not ready: {_state['status']}")
    with _gen_lock:
        input_dir = os.path.join(COMFY_DIR, "input")
        os.makedirs(input_dir, exist_ok=True)
        with open(os.path.join(input_dir, "keyframe.png"), "wb") as f:
            f.write(base64.b64decode(job.image_b64))
        prefix = f"video_{job.seed}_{uuid.uuid4().hex[:8]}"
        wf = job.workflow if job.workflow is not None else _workflow(job, prefix)
        r = requests.post(f"{COMFY_URL}/prompt",
                          json={"prompt": wf}, timeout=60)
        if r.status_code != 200:
            raise HTTPException(502, f"comfy /prompt: {r.text[:1000]}")
        prompt_id = r.json()["prompt_id"]
        deadline = time.time() + 2400
        while time.time() < deadline:
            time.sleep(5)
            h = requests.get(f"{COMFY_URL}/history/{prompt_id}",
                             timeout=30).json()
            if prompt_id not in h:
                continue
            status = h[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                raise HTTPException(
                    502, "comfy execution error: "
                    + json.dumps(status)[:2000])
            if status.get("completed"):
                break
        else:
            raise HTTPException(504, "comfy generation timed out")
        files = sorted(
            glob.glob(os.path.join(COMFY_DIR, "output", prefix + "*.mp4")),
            key=os.path.getmtime)
        if not files:
            files = sorted(
                glob.glob(os.path.join(COMFY_DIR, "output", "**", "*.mp4"),
                          recursive=True), key=os.path.getmtime)
        if not files:
            raise HTTPException(502, "no mp4 produced")
        with open(files[-1], "rb") as f:
            return f.read()


def _deliver(job: VideoJob, mp4: bytes):
    if job.output_put_url:
        req = urllib.request.Request(
            job.output_put_url, data=mp4, method="PUT",
            headers={"Content-Type": "video/mp4"})
        urllib.request.urlopen(req)
        return {"ok": True, "bytes": len(mp4), "delivered": "output_put_url"}
    return None


@app.post("/generate")
def generate(job: VideoJob):
    mp4 = _generate(job)
    delivered = _deliver(job, mp4)
    if delivered is not None:
        return JSONResponse(delivered)
    return Response(content=mp4, media_type="video/mp4")


@app.post("/")
async def queue_entry(request: Request):
    """Salad Job Queue entry: job JSON in, JSON result out."""
    try:
        job = VideoJob(**(await request.json()))
        mp4 = _generate(job)
    except HTTPException as e:
        return JSONResponse({"ok": False, "error": str(e.detail)})
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"})
    delivered = _deliver(job, mp4)
    if delivered is not None:
        return JSONResponse(delivered)
    return JSONResponse(
        {"ok": True, "bytes": len(mp4),
         "mp4_b64": base64.b64encode(mp4).decode()})
