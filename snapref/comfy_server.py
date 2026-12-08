"""SaladCloud shim for ComfyUI + SnapRef Moss (test line, 2026-12-08).

Runs ComfyUI (pinned v0.47.4) with the SnapRef Moss PRE1 node on
127.0.0.1:8188 and exposes the same queue contract as the SDXL line:

  GET  /health   -> {"status": ..., "model_loaded": bool}
  POST /         -> Salad Job Queue entry: job JSON in, JSON result out
  POST /generate -> same job JSON

Boot sequence (background thread): download the MOSS-Image files from
Comfy-Org/MOSS-Image on HF into ComfyUI's model folders, launch
ComfyUI, wait until /system_stats answers, then model_loaded=true.
run.sh starts the Salad queue worker only after that, so no job can
arrive before the stack is ready.

Job JSON:
  prompt          scene-only prompt (do NOT describe the character)
  negative_prompt default: the SnapRef card's negative
  ref_image_b64   reference picture (PNG/JPEG bytes, base64)
  width, height   default 832x1216 (MOSS bucket)
  seed            default 1
  steps           default 28 (card setting)
  cfg             default 4.0 (card setting)
  strength        SnapRef Strength, default 1.0 (as trained)
  fidelity        SnapRef Fidelity, default 1.0 (as trained)
  unet_name       default moss_image_base_bf16.safetensors
  unet_url        if set and the file is missing, download it first
                  (e.g. a Civitai download-endpoint URL for Hassaku)
  clip_name       default qwen3.5_9b_bf16.safetensors
  output_put_url  if set, PUT the PNG there instead of returning b64

Result JSON: {"png_b64": ..., "gen_seconds": float,
              "vram_total_gb": float, "vram_free_gb": float,
              "unet_name": str, "clip_name": str}
"""
import base64
import io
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
from fastapi.responses import JSONResponse
from pydantic import BaseModel

COMFY = "http://127.0.0.1:8188"
COMFY_DIR = "/app/ComfyUI"
HF_REPO = "Comfy-Org/MOSS-Image"

# Repo-relative paths inside Comfy-Org/MOSS-Image; hf_hub_download with
# local_dir=<ComfyUI>/models lands each file at models/<repo path>.
# Both main weights are bf16 — the model card's reference config. The
# int8_convrot TE used in v2-v4 is a quantized checkpoint that needs
# comfy_kitchen, whose CUDA backend aborts at import on Salad nodes
# (see Dockerfile note); with hf_xet the bf16 TE's 19.3GB downloads in
# ~3 minutes, so the quantized variant is no longer needed.
MODEL_FILES = [
    "diffusion_models/moss_image_base_bf16.safetensors",
    "text_encoders/qwen3.5_9b_bf16.safetensors",
    "vae/flux2-vae_small.safetensors",
]

app = FastAPI(title="buena-comfy-snapref-salad")
_state = {"status": "booting", "model_loaded": False, "error": None}
_gen_lock = threading.Lock()


def _log(msg: str) -> None:
    print(f"[comfy-shim] {msg}", flush=True)


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _download_models() -> None:
    from huggingface_hub import hf_hub_download

    models_root = os.path.join(COMFY_DIR, "models")
    for repo_path in MODEL_FILES:
        dest = os.path.join(models_root, repo_path)
        name = os.path.basename(repo_path)
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            _log(f"model present: {name}")
            continue
        _log(f"downloading {repo_path} ...")
        # Download in a thread and log subtree growth every 60s so the
        # Salad log stream shows whether bytes are actually moving
        # (v1 stalled invisibly for ~55 min on the first file).
        done = {}

        def _dl():
            try:
                hf_hub_download(repo_id=HF_REPO, filename=repo_path,
                                local_dir=models_root)
                done["ok"] = True
            except Exception as e:  # noqa: BLE001
                done["error"] = f"{type(e).__name__}: {e}"

        t = threading.Thread(target=_dl, daemon=True)
        t.start()
        # Measure the whole models tree: with local_dir, huggingface_hub
        # stages bytes under models/.cache before placing the final file,
        # so watching only the destination subfolder reads 0 MB until
        # completion (v2 logging bug, fixed here).
        while t.is_alive():
            t.join(timeout=60)
            if t.is_alive():
                mb = _dir_size(models_root) / 2**20
                _log(f"downloading {name}: {mb:.0f} MB in models tree")
        if "error" in done:
            raise RuntimeError(f"download failed for {name}: {done['error']}")
        _log(f"model ready: {name} ({os.path.getsize(dest)} bytes)")


_comfy_proc = None


def _tail_comfy_log(path: str = "/tmp/comfyui.log") -> None:
    # Stream the child's log file into the shim's own stdout. In v1-v3
    # the child wrote ONLY to this file, so its banner, progress and any
    # traceback were invisible in the Salad log stream and a dead or
    # hung ComfyUI looked like pure silence for the full 30-min wait.
    while not os.path.exists(path):
        time.sleep(1)
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if line:
                _log("[comfyui] " + line.decode("utf-8", "replace").rstrip())
            else:
                time.sleep(1)


def _wait_comfy(timeout: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _comfy_proc is not None:
            rc = _comfy_proc.poll()
            if rc is not None:
                raise RuntimeError(f"ComfyUI exited early, code {rc}")
        try:
            r = requests.get(COMFY + "/system_stats", timeout=5)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError("ComfyUI did not come up")


def _boot() -> None:
    global _comfy_proc
    try:
        _download_models()
        _log("launching ComfyUI")
        _comfy_proc = subprocess.Popen(
            [sys.executable, "-u", "main.py", "--listen", "127.0.0.1",
             "--port", "8188", "--disable-auto-launch"],
            cwd=COMFY_DIR,
            stdout=open("/tmp/comfyui.log", "wb"),
            stderr=subprocess.STDOUT,
        )
        threading.Thread(target=_tail_comfy_log, daemon=True).start()
        _wait_comfy()
        _state["status"] = "ready"
        _state["model_loaded"] = True
        _log("ComfyUI ready")
    except Exception as e:  # noqa: BLE001
        _state["status"] = "boot_error"
        _state["error"] = f"{type(e).__name__}: {e}"
        _log(f"boot failed: {_state['error']}")


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_boot, daemon=True).start()


@app.get("/health")
def health():
    return {"status": _state["status"], "model_loaded": _state["model_loaded"],
            "error": _state["error"]}


class SnapJob(BaseModel):
    prompt: str
    negative_prompt: str = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
    ref_image_b64: str
    width: int = 832
    height: int = 1216
    seed: int = 1
    steps: int = 28
    cfg: float = 4.0
    strength: float = 1.0
    fidelity: float = 1.0
    unet_name: str = "moss_image_base_bf16.safetensors"
    unet_url: str = ""
    clip_name: str = "qwen3.5_9b_bf16.safetensors"
    output_put_url: str = ""


def _ensure_unet(job: SnapJob) -> None:
    dest = os.path.join(COMFY_DIR, "models", "diffusion_models", job.unet_name)
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        return
    if not job.unet_url:
        raise HTTPException(400, f"unet {job.unet_name} not present and no unet_url")
    _log(f"downloading extra unet {job.unet_name} ...")
    tmp = dest + ".part"
    with requests.get(job.unet_url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    os.replace(tmp, dest)
    _log(f"extra unet ready: {job.unet_name} ({os.path.getsize(dest)} bytes)")


def _workflow(job: SnapJob, ref_name: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": job.unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": job.clip_name, "type": "moss_image",
                         "device": "default"}},
        "3": {"class_type": "VAELoader",
              "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
        "4": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["2", 0], "text": job.prompt}},
        "5": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["2", 0], "text": job.negative_prompt}},
        "6": {"class_type": "EmptyFlux2LatentImage",
              "inputs": {"width": job.width, "height": job.height,
                         "batch_size": 1}},
        "13": {"class_type": "SnapRefMossAdvanced",
               "inputs": {"model": ["1", 0], "vae": ["3", 0],
                          "adapter": "snapref_moss_v1_pre1.safetensors",
                          "image_1": ["11", 0], "strength": job.strength,
                          "fidelity": job.fidelity, "background": "auto",
                          "weight_1": 1.0}},
        "7": {"class_type": "SkipLayerGuidanceDiTSimple",
              "inputs": {"model": ["13", 0], "double_layers": "",
                         "single_layers": "22", "start_percent": 0.0,
                         "end_percent": 1.0}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["7", 0], "positive": ["4", 0],
                         "negative": ["5", 0], "latent_image": ["6", 0],
                         "seed": job.seed, "steps": job.steps, "cfg": job.cfg,
                         "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 1.0}},
        "9": {"class_type": "VAEDecode",
              "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage",
               "inputs": {"images": ["9", 0], "filename_prefix": "snapref"}},
        "11": {"class_type": "LoadImage",
               "inputs": {"image": ref_name}},
    }


def _generate(job: SnapJob) -> dict:
    if not _state["model_loaded"]:
        raise HTTPException(503, f"not ready: {_state['status']} {_state['error']}")
    _ensure_unet(job)
    ref_bytes = base64.b64decode(job.ref_image_b64)
    ref_name = f"snapref_ref_{uuid.uuid4().hex[:12]}.png"
    up = requests.post(COMFY + "/upload/image",
                       files={"image": (ref_name, io.BytesIO(ref_bytes),
                                        "image/png")},
                       data={"type": "input", "overwrite": "true"},
                       timeout=60)
    up.raise_for_status()

    client_id = uuid.uuid4().hex
    t0 = time.time()
    pr = requests.post(COMFY + "/prompt",
                       json={"prompt": _workflow(job, ref_name),
                             "client_id": client_id},
                       timeout=60)
    if pr.status_code != 200:
        raise HTTPException(500, f"comfy /prompt -> {pr.status_code}: {pr.text[:800]}")
    pid = pr.json()["prompt_id"]

    deadline = t0 + 1800
    entry = None
    while time.time() < deadline:
        time.sleep(3)
        hr = requests.get(f"{COMFY}/history/{pid}", timeout=30)
        hist = hr.json()
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise HTTPException(500, "comfy execution error: "
                                    + json.dumps(st)[:1200])
            if st.get("completed"):
                break
    if entry is None:
        raise HTTPException(500, "comfy generation timed out")
    gen_seconds = time.time() - t0

    images = entry["outputs"]["10"]["images"]
    img = images[0]
    vr = requests.get(COMFY + "/view",
                      params={"filename": img["filename"],
                              "subfolder": img.get("subfolder", ""),
                              "type": img.get("type", "output")},
                      timeout=120)
    vr.raise_for_status()
    png = vr.content

    stats = requests.get(COMFY + "/system_stats", timeout=10).json()
    dev = (stats.get("devices") or [{}])[0]
    meta = {
        "gen_seconds": round(gen_seconds, 1),
        "vram_total_gb": round(dev.get("vram_total", 0) / 2**30, 2),
        "vram_free_gb": round(dev.get("vram_free", 0) / 2**30, 2),
        "unet_name": job.unet_name,
        "clip_name": job.clip_name,
    }
    if job.output_put_url:
        put = requests.put(job.output_put_url, data=png,
                           headers={"Content-Type": "image/png"}, timeout=300)
        put.raise_for_status()
        return {"ok": True, **meta}
    return {"png_b64": base64.b64encode(png).decode(), **meta}


@app.post("/generate")
def generate(job: SnapJob):
    with _gen_lock:
        return _generate(job)


@app.post("/")
async def queue_entry(request: Request):
    job = SnapJob(**(await request.json()))
    with _gen_lock:
        return JSONResponse(_generate(job))
