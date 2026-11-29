"""SaladCloud inference server for the buena SDXL line (v1, 2026-11-29).

A faithful port of the Modal app's plain production paths
(modal_app.py SDXLGen.generate):
  - txt2img with prompt_engine "sdembed" (default) or "plain"
  - img2img (plain string path, exactly as on Modal)
  - LoRA via cross_attention_kwargs scale, loaded per job from a URL
    and cached on the ephemeral disk by URL hash
NOT ported (stay on Modal): IP-Adapter, ControlNet, regional
(Attention Couple), prompt switch, DEV-002 generate_dev002.

Endpoints:
  GET  /health   -> {"status": ..., "model_loaded": bool}
  POST /generate -> job JSON; returns PNG bytes, or JSON when the job
                    carries output_put_url (PNG is PUT there instead)
  POST /         -> Salad Job Queue entry point: same job JSON in,
                    JSON result out (PNG as base64 only when no
                    output_put_url was given; prefer output_put_url)

Environment:
  MODEL_URL   direct URL of the base checkpoint .safetensors
  MODEL_NAME  local filename (default model.safetensors)
  MODELS_DIR  cache dir (default /models)
"""
import base64
import hashlib
import io
import os
import threading
import urllib.request

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

MODELS_DIR = os.environ.get("MODELS_DIR", "/models")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "hf-cache"), exist_ok=True)

app = FastAPI(title="buena-sdxl-salad")

_state = {"status": "booting", "pipe": None, "pipe_img2img": None,
          "lora_loaded": None}
_gen_lock = threading.Lock()


class GenerateJob(BaseModel):
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 32
    guidance: float = 7.0
    seed: int = 0
    lora_url: str = ""
    lora_scale: float = 0.8
    prompt_engine: str = "sdembed"
    init_image_b64: str = ""
    strength: float = 0.5
    output_put_url: str = ""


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


def _url_file(url: str, suffix: str) -> str:
    h = hashlib.sha256(url.encode()).hexdigest()[:16]
    return os.path.join(MODELS_DIR, f"cache_{h}{suffix}")


def _load_pipeline(model_path: str) -> None:
    import torch
    from diffusers import (StableDiffusionXLImg2ImgPipeline,
                           StableDiffusionXLPipeline)

    pipe = StableDiffusionXLPipeline.from_single_file(
        model_path, torch_dtype=torch.float16)
    _state["pipe"] = pipe
    _state["pipe_img2img"] = StableDiffusionXLImg2ImgPipeline(
        **pipe.components)
    pipe.to("cuda")
    _state["pipe_img2img"].to("cuda")
    _state["status"] = "ready"


def _boot() -> None:
    url = os.environ.get("MODEL_URL", "")
    if not url:
        _state["status"] = "no_model_url"
        return
    try:
        name = os.environ.get("MODEL_NAME", "model.safetensors")
        path = _download(url, os.path.join(MODELS_DIR, name))
        _load_pipeline(path)
    except Exception as e:  # surfaced via /health, not a silent death
        _state["status"] = f"boot_error: {e}"


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_boot, daemon=True).start()


@app.get("/health")
def health():
    return {"status": _state["status"],
            "model_loaded": _state["pipe"] is not None,
            "lora_loaded": _state["lora_loaded"]}


def _ensure_lora(job: GenerateJob) -> None:
    """Load the job's LoRA (cached by URL); unload when the job has none."""
    pipe = _state["pipe"]
    want = job.lora_url or None
    if _state["lora_loaded"] == want:
        return
    if _state["lora_loaded"] is not None:
        pipe.unload_lora_weights()
        _state["lora_loaded"] = None
    if want:
        path = _download(want, _url_file(want, ".safetensors"))
        pipe.load_lora_weights(path)
        _state["lora_loaded"] = want


def _generate_png(job: GenerateJob) -> bytes:
    import torch
    from PIL import Image

    if _state["pipe"] is None:
        raise HTTPException(503, f"model not ready: {_state['status']}")
    with _gen_lock:
        _ensure_lora(job)
        pipe = _state["pipe"]
        kwargs = {}
        if job.lora_url:
            kwargs["cross_attention_kwargs"] = {"scale": job.lora_scale}
        generator = (torch.Generator("cuda").manual_seed(job.seed)
                     if job.seed else None)
        if job.init_image_b64:
            init = Image.open(io.BytesIO(
                base64.b64decode(job.init_image_b64))).convert("RGB")
            result = _state["pipe_img2img"](
                prompt=job.prompt,
                negative_prompt=job.negative_prompt or None,
                image=init, strength=job.strength,
                num_inference_steps=job.steps,
                guidance_scale=job.guidance,
                generator=generator, **kwargs)
        elif job.prompt_engine == "sdembed":
            from sd_embed.embedding_funcs import (
                get_weighted_text_embeddings_sdxl)

            (pe, npe, ppe, nppe) = get_weighted_text_embeddings_sdxl(
                pipe, prompt=job.prompt,
                neg_prompt=job.negative_prompt or "",
                lora_scale=job.lora_scale if job.lora_url else None)
            result = pipe(
                prompt_embeds=pe, negative_prompt_embeds=npe,
                pooled_prompt_embeds=ppe, negative_pooled_prompt_embeds=nppe,
                width=job.width, height=job.height,
                num_inference_steps=job.steps,
                guidance_scale=job.guidance,
                generator=generator, **kwargs)
        else:
            result = pipe(
                prompt=job.prompt,
                negative_prompt=job.negative_prompt or None,
                width=job.width, height=job.height,
                num_inference_steps=job.steps,
                guidance_scale=job.guidance,
                generator=generator, **kwargs)
        buf = io.BytesIO()
        result.images[0].save(buf, format="PNG")
        return buf.getvalue()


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
    png = _generate_png(job)
    delivered = _deliver(job, png)
    if delivered is not None:
        return JSONResponse(delivered)
    return Response(content=png, media_type="image/png")


@app.post("/")
async def queue_entry(request: Request):
    """Salad Job Queue style entry: job JSON in, JSON result out."""
    job = GenerateJob(**(await request.json()))
    png = _generate_png(job)
    delivered = _deliver(job, png)
    if delivered is not None:
        return JSONResponse(delivered)
    return JSONResponse(
        {"ok": True, "bytes": len(png),
         "png_b64": base64.b64encode(png).decode()})
