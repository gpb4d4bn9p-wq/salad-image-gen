# Salad anima line — Anima taste-test worker (2026-12-28)

Separate container group (**buena-anima**) + queue (**anima-jobs**)
that runs the Anima base model (CircleStone Labs × Comfy Org) so the
house can taste-test the Anima ecosystem without touching the
Illustrious mainline. The mainline txt2img group (buena-sdxl /
gen-jobs), buena-redraw and buena-inpaint are untouched.

## What it does
- Anima is a Cosmos-Predict2-derived DiT + Qwen3 text encoder, so the
  official execution path is **ComfyUI** (native support), not the
  diffusers stack the other Salad lines use.
- The image carries ComfyUI **v0.50.0** (pinned) at /opt/ComfyUI,
  run headless on 127.0.0.1:8188, plus a FastAPI shim (`server.py`)
  on :8000 that translates each queue job into a ComfyUI API
  workflow (flattened from the official "Anima Base v1" template):
  UNETLoader → LoraLoader chain → KSampler, CLIPLoader
  (qwen_3_06b_base, type `stable_diffusion`), VAELoader
  (qwen_image_vae), VAEDecode, SaveImage. Results return in the
  house queue shape ({"ok", "bytes", "png_b64", "seed_used",
  "elapsed_s", "model"}).
- Model files are downloaded at boot by `download_models.py` from
  the official HF repo `circlestone-labs/Anima` (split_files):
  anima-turbo-v1.2b (default), anima-base-v1.0, qwen_3_06b_base,
  qwen_image_vae — about 9.3 GB total, so cold starts are slow.
- /health exposes the ComfyUI log tail while not ready (this org
  cannot read container stdout via API; the tail is the window).

## Job shape
`{"name", "input"}` with input:
- `prompt` (required), `negative_prompt` ("" → official Anima
  negative), `width`/`height` (1024), `steps` / `guidance`
  (omitted → per-model defaults: turbo 10 steps / CFG 1.0,
  base 30 steps / CFG 4.0), `seed` (0 → random, reported back as
  `seed_used`), `model` ("turbo" | "base"), `sampler_name` /
  `scheduler` (euler / simple), `loras` [{url, scale}] (fetched
  into models/loras, cached by URL hash) or [{name, scale}] for a
  file already present there, `output_put_url`.
- Baked into the image: two character LoRAs —
  `anima_buena_vista_ver1.0.safetensors` (guppis49889 / Civitai
  547941 anima_v1.0, sha256 f6d90253…) and
  `victoirepisa_anima_v1.safetensors` (ayasesuki / Civitai
  2413052 Anima, sha256 b2974802…). They are stored in the repo
  as 8 MiB chunks under `anima/assets/` and assembled by the
  Dockerfile, because release-asset upload (uploads.github.com)
  returned 401 in the build session while the Git Data API
  worked. Job LoRA specs accept {name, scale} for these.
- LoRA jobs must chain via **LoraLoaderModelOnly** (the shim does
  this): the model+clip LoraLoader path failed instantly for
  every LoRA job in the first deployment, while model-only
  chaining works for both tested LoRAs on Base and Turbo.

## Image
GHCR `ghcr.io/gpb4d4bn9p-wq/salad-image-gen:anima`, built by
`.github/workflows/build-anima.yml` (context = this directory).

## Operate
Group/queue live under org buena-image-gen / project image-gen.
`salad_anima_ctl.py start|stop|status`, jobs via
`salad_anima_run.py <jobs.json>` (outputs land in
outputs/anima_<name>.png). Keep the group stopped when not in use
(batch priority, RTX 3090 class — same as the other lines).
