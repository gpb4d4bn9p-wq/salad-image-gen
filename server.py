"""SaladCloud inference server for the buena SDXL line (v2, 2026-12-11).

A faithful port of the Modal app's plain production paths
(modal_app.py SDXLGen.generate):
  - txt2img with prompt_engine "sdembed" (default) or "plain"
  - img2img (plain string path, exactly as on Modal)
  - LoRA loaded per job from URLs and cached on the ephemeral disk
    by URL hash. Two shapes, mirroring the Modal app:
      * legacy single: `lora_url` + `lora_scale` — unnamed load,
        strength via cross_attention_kwargs scale (unchanged v1
        behaviour, so pre-existing jobs reproduce identically)
      * multi: `loras`: [{"url": ..., "scale": ...}, ...] — named
        adapters (m0, m1, ...) addressed per job with set_adapters,
        exactly like Modal's dual_lora containers; strength comes
        from adapter_weights, sd_embed gets lora_scale=None
    LoRA files are always loaded via dir + weight_name: a bare file
    path makes diffusers 0.35's load_lora_weights treat it as an HF
    repo id (Modal pe_styled_w10 crash-loop lesson, 2026-12-01).
NOT ported (stay on Modal): IP-Adapter, ControlNet, regional
(Attention Couple), prompt switch, DEV-002 generate_dev002.

Endpoints:
  GET  /health   -> {"status": ..., "model_loaded": bool, ...}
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
          "lora_mode": None, "lora_single": None, "lora_multi": [],
          "last_error": ""}
_gen_lock = threading.Lock()


class LoraSpec(BaseModel):
    url: str
    scale: float = 0.8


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
    loras: list[LoraSpec] = []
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
            "lora_mode": _state["lora_mode"],
            "lora_single": _state["lora_single"],
            "lora_multi": _state["lora_multi"],
            "last_error": _state["last_error"]}


def _force_clear_adapters() -> None:
    """Unconditionally clear every LoRA adapter from the pipeline.

    A load that fails halfway (bad URL, unreadable file) can leave an
    adapter name registered in PEFT while our tracked state says
    "nothing loaded". If clearing is gated on the tracked state, the
    stale registration is never removed and every later load of the
    same name dies with "Adapter name m0 already in use" until the
    process restarts (outages 2026-12-19 x3). So: always attempt the
    unload, and explicitly delete any adapter names still listed.
    """
    pipe = _state["pipe"]
    if pipe is not None:
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass
        try:
            names = []
            getter = getattr(pipe, "get_list_adapters", None)
            if callable(getter):
                listed = getter()
                if isinstance(listed, dict):
                    for v in listed.values():
                        names.extend(v or [])
                elif isinstance(listed, (list, tuple)):
                    names.extend(listed)
            deleter = getattr(pipe, "delete_adapters", None)
            if names and callable(deleter):
                deleter(list(dict.fromkeys(names)))
        except Exception:
            pass
    _state["lora_mode"] = None
    _state["lora_single"] = None
    _state["lora_multi"] = []


def _unload_loras() -> None:
    _force_clear_adapters()


def _load_one(url: str, adapter_name: str = None) -> None:
    """Download (cached) and load one LoRA via dir + weight_name."""
    path = _download(url, _url_file(url, ".safetensors"))
    kwargs = {"weight_name": os.path.basename(path)}
    if adapter_name:
        kwargs["adapter_name"] = adapter_name
    _state["pipe"].load_lora_weights(os.path.dirname(path), **kwargs)


def _ensure_loras(job: GenerateJob) -> str:
    """Bring the pipeline's LoRA state in line with the job.

    Returns the active mode: "multi", "single" or "" (none). Mirrors
    Modal: multi jobs address named adapters with set_adapters on
    every call; the legacy single path keeps the unnamed load +
    cross_attention_kwargs scale behaviour of v1.
    """
    pipe = _state["pipe"]
    if job.loras:
        urls = [spec.url for spec in job.loras]
        if _state["lora_mode"] != "multi" or _state["lora_multi"] != urls:
            _unload_loras()
            try:
                for i, spec in enumerate(job.loras):
                    _load_one(spec.url, adapter_name=f"m{i}")
            except Exception:
                # A half-finished load must not poison later jobs:
                # clear whatever got registered, then surface the error.
                _force_clear_adapters()
                raise
            _state["lora_mode"] = "multi"
            _state["lora_multi"] = urls
        pipe.set_adapters(
            [f"m{i}" for i in range(len(urls))],
            adapter_weights=[spec.scale for spec in job.loras])
        return "multi"
    want = job.lora_url or None
    if _state["lora_mode"] != "single" or _state["lora_single"] != want:
        _unload_loras()
        if want:
            try:
                _load_one(want)
            except Exception:
                _force_clear_adapters()
                raise
            _state["lora_mode"] = "single"
            _state["lora_single"] = want
    return "single" if want else ""


def _generate_png(job: GenerateJob) -> bytes:
    import torch
    from PIL import Image

    if _state["pipe"] is None:
        raise HTTPException(503, f"model not ready: {_state['status']}")
    with _gen_lock:
        try:
            mode = _ensure_loras(job)
        except Exception as e:
            _state["last_error"] = f"lora: {type(e).__name__}: {e}"
            raise
        pipe = _state["pipe"]
        kwargs = {}
        if mode == "single":
            kwargs["cross_attention_kwargs"] = {"scale": job.lora_scale}
        generator = (torch.Generator("cuda").manual_seed(job.seed)
                     if job.seed else None)
        try:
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
                    lora_scale=job.lora_scale if mode == "single" else None)
                result = pipe(
                    prompt_embeds=pe, negative_prompt_embeds=npe,
                    pooled_prompt_embeds=ppe,
                    negative_pooled_prompt_embeds=nppe,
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
        except Exception as e:
            _state["last_error"] = f"generate: {type(e).__name__}: {e}"
            raise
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
