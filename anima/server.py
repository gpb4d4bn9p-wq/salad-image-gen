"""SaladCloud inference shim for the buena ANIMA taste-test line
(2026-12-28).

Unlike the SDXL lines (diffusers, salad/server.py), Anima is a
Cosmos-Predict2-derived DiT with a Qwen3 text encoder, so the official
execution path is ComfyUI (native support). This container therefore
runs:

  - ComfyUI (v0.50.0, pinned in the Dockerfile) on 127.0.0.1:8188
  - this FastAPI shim on :8000, which translates each queue job into
    a ComfyUI API workflow, submits it, polls /history, fetches the
    PNG via /view and returns it in the house queue shape
    ({"ok", "bytes", "png_b64", ...}) so the salad_*_run.py pattern
    works unchanged.

Workflow (flattened from the official "Anima Base v1" template,
subgraph inlined):
  UNETLoader -> [LoraLoader x N] -> KSampler
  CLIPLoader (qwen_3_06b_base, type "stable_diffusion") -> same
  LoraLoader chain -> CLIPTextEncode x2 -> KSampler
  VAELoader (qwen_image_vae) -> VAEDecode -> SaveImage

Model files are downloaded from Hugging Face at boot by
download_models.py (before ComfyUI starts) into the ComfyUI model
tree:
  diffusion_models/anima-turbo-v1.2b.safetensors  (default)
  diffusion_models/anima-base-v1.0.safetensors     (job model="base")
  text_encoders/qwen_3_06b_base.safetensors
  vae/qwen_image_vae.safetensors

Job fields:
  prompt, negative_prompt ("" -> official Anima negative),
  width, height, steps (None -> per-model default),
  guidance (None -> per-model default: turbo 1.0 / base 4.0),
  seed (0 -> random; the used seed is reported back),
  model ("turbo" | "base"), sampler_name, scheduler,
  loras [{url, scale} | {name, scale}] (url: downloaded into
  models/loras, cached by URL hash; name: a file already present
  there, e.g. the baked-in Buena Vista LoRA), chained as LoraLoader
  with strength_model=strength_clip),
  output_put_url (same delivery convention as the other lines).

This worker serves its own container group (buena-anima) and queue
(anima-jobs). The mainline buena-sdxl group is untouched.
"""
import base64
import hashlib
import io
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_DIR = os.environ.get("COMFY_DIR", "/opt/ComfyUI")
COMFY_LOG = os.environ.get("COMFY_LOG", "/tmp/comfy.log")
GEN_TIMEOUT_S = int(os.environ.get("GEN_TIMEOUT_S", "900"))

MODELS = {
    "turbo": "anima-turbo-v1.2b.safetensors",
    "base": "anima-base-v1.0.safetensors",
}
TE_NAME = "qwen_3_06b_base.safetensors"
VAE_NAME = "qwen_image_vae.safetensors"
DEFAULT_NEGATIVE = ("worst quality, low quality, score_1, score_2, "
                    "score_3, blurry, jpeg artifacts, sepia")
MODEL_DEFAULTS = {"turbo": {"steps": 10, "guidance": 1.0},
                  "base": {"steps": 30, "guidance": 4.0}}

app = FastAPI(title="buena-anima-salad")

_state = {"status": "booting", "comfy_ready": False, "last_error": ""}
_gen_lock = threading.Lock()


class LoraSpec(BaseModel):
    url: str = ""
    name: str = ""
    scale: float = 0.8


class GenerateJob(BaseModel):
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int | None = None
    guidance: float | None = None
    seed: int = 0
    model: str = "turbo"
    sampler_name: str = "euler"
    scheduler: str = "simple"
    loras: list[LoraSpec] = []
    output_put_url: str = ""


def _model_files_present() -> bool:
    base = os.path.join(COMFY_DIR, "models")
    need = [os.path.join(base, "diffusion_models", MODELS["turbo"]),
            os.path.join(base, "text_encoders", TE_NAME),
            os.path.join(base, "vae", VAE_NAME)]
    return all(os.path.isfile(p) and os.path.getsize(p) > 0
               for p in need)


def _comfy_alive() -> bool:
    try:
        req = urllib.request.Request(COMFY + "/system_stats")
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _monitor() -> None:
    while True:
        alive = _comfy_alive()
        _state["comfy_ready"] = alive
        if alive and _model_files_present():
            _state["status"] = "ready"
        elif not _model_files_present():
            _state["status"] = "missing_model_files"
        else:
            _state["status"] = "waiting_for_comfy"
        time.sleep(5)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_monitor, daemon=True).start()


def _comfy_log_tail(n: int = 1500) -> str:
    try:
        with open(COMFY_LOG, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read().decode(errors="replace")
    except Exception:
        return ""


@app.get("/health")
def health():
    ready = _state["status"] == "ready"
    out = {"status": _state["status"],
           "model_loaded": ready,
           "comfy_ready": _state["comfy_ready"],
           "last_error": _state["last_error"]}
    if not ready:
        out["comfy_log_tail"] = _comfy_log_tail()
    return out


def _download(url: str, dest: str) -> str:
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "buena-salad/1"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _ensure_lora(spec: LoraSpec) -> str:
    if spec.name:
        path = os.path.join(COMFY_DIR, "models", "loras", spec.name)
        if not (os.path.isfile(path) and os.path.getsize(path) > 0):
            raise HTTPException(400, f"baked-in lora not found: {spec.name}")
        return spec.name
    if not spec.url:
        raise HTTPException(400, "lora spec needs url or name")
    h = hashlib.sha256(spec.url.encode()).hexdigest()[:16]
    dest = os.path.join(COMFY_DIR, "models", "loras",
                        f"cache_{h}.safetensors")
    _download(spec.url, dest)
    return os.path.basename(dest)


def _build_workflow(job: GenerateJob, seed: int):
    if job.model not in MODELS:
        raise HTTPException(400, f"unknown model: {job.model}")
    defaults = MODEL_DEFAULTS[job.model]
    steps = job.steps if job.steps is not None else defaults["steps"]
    cfg = job.guidance if job.guidance is not None else defaults["guidance"]
    wf = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": MODELS[job.model],
                         "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": TE_NAME, "type": "stable_diffusion",
                         "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
    }
    model_src = ["1", 0]
    clip_src = ["2", 0]
    for i, spec in enumerate(job.loras):
        nid = f"lora{i}"
        # Model-only chaining: Anima character LoRAs (kohya
        # networks.lora_anima) carry DiT keys only, and the official
        # Anima template also routes its LoRA via
        # LoraLoaderModelOnly. The CLIP path stays untouched.
        wf[nid] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": model_src,
                              "lora_name": _ensure_lora(spec),
                              "strength_model": spec.scale}}
        model_src = [nid, 0]
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"clip": clip_src, "text": job.prompt}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"clip": clip_src,
                          "text": job.negative_prompt or DEFAULT_NEGATIVE}}
    wf["6"] = {"class_type": "EmptyLatentImage",
               "inputs": {"width": job.width, "height": job.height,
                          "batch_size": 1}}
    wf["7"] = {"class_type": "KSampler",
               "inputs": {"model": model_src, "positive": ["4", 0],
                          "negative": ["5", 0], "latent_image": ["6", 0],
                          "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": job.sampler_name,
                          "scheduler": job.scheduler, "denoise": 1.0}}
    wf["8"] = {"class_type": "VAEDecode",
               "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
    wf["9"] = {"class_type": "SaveImage",
               "inputs": {"images": ["8", 0],
                          "filename_prefix": "anima_out"}}
    return wf


def _comfy_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        COMFY + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"comfy POST {path} -> HTTP {e.code}: {body}")


def _comfy_get(path: str) -> bytes:
    req = urllib.request.Request(COMFY + path)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _generate(job: GenerateJob):
    if _state["status"] != "ready":
        raise HTTPException(503, f"not ready: {_state['status']}")
    seed = job.seed if job.seed else random.randint(1, 2**31 - 1)
    with _gen_lock:
        t0 = time.time()
        try:
            wf = _build_workflow(job, seed)
            resp = _comfy_post("/prompt", {"prompt": wf,
                                           "client_id": "buena-anima"})
            pid = resp["prompt_id"]
            deadline = t0 + GEN_TIMEOUT_S
            image_ref = None
            while time.time() < deadline:
                time.sleep(2)
                hist = json.loads(_comfy_get(f"/history/{pid}").decode())
                entry = hist.get(pid)
                if not entry:
                    continue
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", [])
                            if m and m[0] == "execution_error"]
                    raise RuntimeError(
                        f"comfy execution_error: {msgs[:1]}")
                for node_out in entry.get("outputs", {}).values():
                    for img in node_out.get("images", []):
                        if img.get("type") == "output":
                            image_ref = img
                            break
                if image_ref:
                    break
            if not image_ref:
                raise RuntimeError("comfy job timed out / no image output")
            q = urllib.parse.urlencode(
                {"filename": image_ref["filename"],
                 "subfolder": image_ref.get("subfolder", ""),
                 "type": "output"})
            png = _comfy_get("/view?" + q)
        except HTTPException:
            raise
        except Exception as e:
            _state["last_error"] = f"generate: {type(e).__name__}: {e}"
            raise
        return png, seed, time.time() - t0


def _deliver(job: GenerateJob, png: bytes):
    if job.output_put_url:
        req = urllib.request.Request(
            job.output_put_url, data=png, method="PUT",
            headers={"Content-Type": "image/png"})
        urllib.request.urlopen(req)
        return {"ok": True, "bytes": len(png), "delivered": "output_put_url"}
    return None


@app.post("/generate")
def generate(job: GenerateJob):
    png, seed, elapsed = _generate(job)
    delivered = _deliver(job, png)
    if delivered is not None:
        delivered.update({"seed_used": seed, "elapsed_s": round(elapsed, 2),
                          "model": job.model})
        return JSONResponse(delivered)
    return Response(content=png, media_type="image/png")


@app.post("/")
async def queue_entry(request: Request):
    """Salad Job Queue style entry: job JSON in, JSON result out.

    Errors are returned in-band ({"ok": false, "error": ...}) with
    HTTP 200 on purpose: this org exposes no container stdout, so
    the job output is the only error channel. A hard HTTP failure
    would be retried by the queue worker and the error text lost.
    """
    job = GenerateJob(**(await request.json()))
    try:
        png, seed, elapsed = _generate(job)
    except Exception as e:
        _state["last_error"] = f"queue: {type(e).__name__}: {e}"
        return JSONResponse(
            {"ok": False, "error": f"{type(e).__name__}: {e}",
             "comfy_log_tail": _comfy_log_tail()})
    delivered = _deliver(job, png)
    if delivered is not None:
        delivered.update({"seed_used": seed, "elapsed_s": round(elapsed, 2),
                          "model": job.model})
        return JSONResponse(delivered)
    return JSONResponse(
        {"ok": True, "bytes": len(png), "seed_used": seed,
         "elapsed_s": round(elapsed, 2), "model": job.model,
         "png_b64": base64.b64encode(png).decode()})
