"""SaladCloud inference server for the buena INPAINT line (2026-12-28).

Fork of salad/redraw/server.py (itself a fork of salad/server.py v2)
that swaps the ControlNet pipe for the one capability this line adds:
mask inpainting, mirroring the house Modal inpaint path
(per_char_pass.inpaint_from + per_character_pass with
padding_mask_crop):

  - StableDiffusionXLInpaintPipeline built from the base pipe's
    components (inpaint_from: only the kwargs the inpaint __init__
    accepts are passed, so ControlNet-style extras are dropped)
  - prompt handling is sd_embed weighted embeddings, cast to the
    UNet dtype, exactly like the Modal caller (no plain-string path,
    no guidance_scale — per_character_pass does not pass one, so the
    pipeline default applies here too)
  - padding_mask_crop is always on (per_char_pass requires it: it
    keeps unmasked pixels bit-identical to the input)
  - the canonical pinpoint-fix shape carries NO character LoRA
    (mole schema would pull the dots back); the shared LoRA
    machinery is still here for jobs that do ask for adapters

Job fields vs the mainline server:
  mask_image_b64  base64 PNG of the inpaint mask ("L"; white = redraw)
  padding         padding_mask_crop margin in px (default 48)

A job with mask_image_b64 set REQUIRES init_image_b64 and is routed
to the inpaint pipe; a job without it falls back to the plain
img2img / txt2img paths exactly like the mainline server.

Defaults in this fork are the Modal inpaint defaults (strength 0.85,
steps 30, res 1024x1024, padding 48) because inpaint is the primary
path here; the fallback paths inherit them when a job leaves the
fields unset.

Seed note: Modal's per_character_pass derives the generator seed as
seed + 101 * (i + 1) per character. This server takes the final
generator seed as-is, so callers reproducing a Modal run pass the
derived value (single-character pass: seed + 101).

This worker serves its own container group (buena-inpaint) and queue
(inpaint-jobs). The mainline buena-sdxl group and buena-redraw are
untouched.

Environment: same as salad/server.py (MODEL_URL / MODEL_NAME /
MODELS_DIR).
"""
import base64
import hashlib
import inspect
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

app = FastAPI(title="buena-inpaint-salad")

_state = {"status": "booting", "pipe": None, "pipe_img2img": None,
          "pipe_inpaint": None,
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
    steps: int = 30
    guidance: float = 7.0
    seed: int = 0
    lora_url: str = ""
    lora_scale: float = 0.8
    loras: list[LoraSpec] = []
    prompt_engine: str = "sdembed"
    init_image_b64: str = ""
    strength: float = 0.85
    mask_image_b64: str = ""
    padding: int = 48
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
                           StableDiffusionXLInpaintPipeline,
                           StableDiffusionXLPipeline)

    pipe = StableDiffusionXLPipeline.from_single_file(
        model_path, torch_dtype=torch.float16)
    _state["pipe"] = pipe
    _state["pipe_img2img"] = StableDiffusionXLImg2ImgPipeline(
        **pipe.components)
    # inpaint_from (per_char_pass.py): share the base pipe's
    # components, passing only what the inpaint __init__ accepts.
    params = set(inspect.signature(
        StableDiffusionXLInpaintPipeline.__init__).parameters) - {"self"}
    _state["pipe_inpaint"] = StableDiffusionXLInpaintPipeline(
        **{k: v for k, v in pipe.components.items() if k in params})
    pipe.to("cuda")
    _state["pipe_img2img"].to("cuda")
    _state["pipe_inpaint"].to("cuda")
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
            "inpaint_loaded": _state["pipe_inpaint"] is not None,
            "lora_mode": _state["lora_mode"],
            "lora_single": _state["lora_single"],
            "lora_multi": _state["lora_multi"],
            "last_error": _state["last_error"]}


def _force_clear_adapters() -> None:
    """Unconditionally clear every LoRA adapter from the pipeline.

    Same as the mainline server (2026-12-19 outage lesson): a
    half-finished load can leave an adapter registered while our
    tracked state says "nothing loaded"; gating the clear on the
    tracked state would poison every later load of the same name.
    The inpaint pipe shares the base pipe's components, so clearing
    on the base pipe clears it for both.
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

    Identical to the mainline server: multi mode addresses named
    adapters with set_adapters on every call; the legacy single path
    keeps the unnamed load + cross_attention_kwargs scale behaviour.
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
            if job.mask_image_b64:
                if _state["pipe_inpaint"] is None:
                    raise HTTPException(
                        503, "inpaint pipe not loaded")
                if not job.init_image_b64:
                    raise HTTPException(
                        400, "inpaint jobs require init_image_b64")
                init = Image.open(io.BytesIO(
                    base64.b64decode(job.init_image_b64))).convert("RGB")
                mask = Image.open(io.BytesIO(
                    base64.b64decode(job.mask_image_b64))).convert("L")
                if mask.size != init.size:
                    raise HTTPException(
                        400, f"mask size {mask.size} != image size "
                             f"{init.size}")
                # Mirror the Modal caller: sd_embed weighted
                # embeddings cast to the UNet dtype, no
                # guidance_scale (pipeline default applies).
                from sd_embed.embedding_funcs import (
                    get_weighted_text_embeddings_sdxl)

                pipe_inpaint = _state["pipe_inpaint"]
                embeds = get_weighted_text_embeddings_sdxl(
                    pipe_inpaint, prompt=job.prompt,
                    neg_prompt=job.negative_prompt or "",
                    lora_scale=job.lora_scale if mode == "single" else 1.0)
                udtype = pipe_inpaint.unet.dtype
                pe, npe, ppe, nppe = (x.to(udtype) for x in embeds)
                result = pipe_inpaint(
                    prompt_embeds=pe, negative_prompt_embeds=npe,
                    pooled_prompt_embeds=ppe,
                    negative_pooled_prompt_embeds=nppe,
                    image=init, mask_image=mask,
                    strength=job.strength,
                    num_inference_steps=job.steps,
                    padding_mask_crop=job.padding,
                    width=job.width, height=job.height,
                    generator=generator, **kwargs)
            elif job.init_image_b64:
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
        except HTTPException:
            raise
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
