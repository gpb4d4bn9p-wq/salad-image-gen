# Salad line — buena SDXL on SaladCloud (v1 scaffolding, 2026-11-29)

Second production line next to Modal (mainline). Built on 和田's
direction of 2026-11-29: 「Saladは運用に追加しない理由がない」
(batch line), AWS judged later by usage. Research basis:
~/workspace/research_notes/aws-gpu-nsfw-gen-20261129-1209/report.md

## What is here
- `Dockerfile` / `requirements.txt` — container with the SAME inference
  stack as Modal (diffusers ~=0.35.0, transformers 4.57.1, sd_embed
  pinned commit) so prompts/seeds behave identically.
- `server.py` — FastAPI inference server. Ports the Modal app's plain
  production paths only: txt2img (sdembed default / plain), img2img
  (plain), per-job LoRA downloaded from a URL and cached by URL hash.
  Endpoints: GET /health, POST /generate (PNG or PUT to
  `output_put_url`), POST / (Job Queue style entry, JSON in/out).
- `salad_client.py` — local CLI mirroring client.py's flags; saves to
  ../outputs/ and prints the path as the last stdout line, so gen_*.py
  drivers can be re-pointed.

## NOT ported (stay on Modal)
IP-Adapter, ControlNet, regional (Attention Couple), prompt switch,
DEV-002 generate_dev002, LoRA training. Salad storage is ephemeral and
its nodes churn: this line is for stateless batch inference only.

## Verified without a GPU (2026-11-29)
- Both files compile; client CLI parses and errors cleanly with no
  endpoint configured.
- TestClient: /health responds, /generate and / return 503 while no
  model is loaded, GenerateJob schema accepts the standard fields.

## Activation checklist (needs 和田 / an account)
1. SaladCloud account + prepaid credits (12-month expiry).
2. Model hosting: the checkpoint (WAI v17, ~6.5GB) and the LoRA stacks
   must sit at direct-download URLs (e.g. Cloudflare R2 / S3 bucket).
   Set MODEL_URL / MODEL_NAME on the container group and
   SALAD_ASSET_BASE for client-side --lora-file.
3. Build & push the image to a registry Salad can pull.
4. Create the container group (RTX 3090 Lowest for batch price, or
   4090; 24GB VRAM class) and confirm the Job Queue delivery contract
   against Salad's current docs — server.py's POST / shape is our
   best-guess contract and is the first thing to verify.
5. Smoke test: one known Modal seed through both lines, compare
   outputs (expect near-identical; tiny GPU numeric differences are
   acceptable per the 2026-11-29 platform discussion).
6. Only then wire a driver (start with a batch-only theme).

## Operating notes
- Cold start pays a ~9GB model download each time a node is (re)born:
  minutes of wall-clock, unbilled on Salad. Batch jobs amortise it;
  one-off interactive fixes do not.
- Outputs must leave the container before it dies: prefer
  output_put_url (presigned PUT) for queue jobs.
- Nothing here changes Modal operations or limits.

## Activation status (2026-11-30 03:15)

- Salad account: org `buena-image-gen` ($5 credits), project `image-gen` created; API key verified (gpu-classes / quotas / containers list all read OK). Projects are portal-only; the API helper now supports `post <path> <json-file>`.
- Image build in this VM works: `podman --root <dir under ~/workspace> --storage-driver vfs build --isolation chroot` (plain run does NOT work: no /dev/fuse for overlay). Podman itself is ephemeral (apt install after VM replacement).
- Registry: GitHub account `gpb4d4bn9p-wq`, public repo `gpb4d4bn9p-wq/salad-image-gen` created 2026-11-30. Plan: GitHub Actions builds the image (no model inside) to GHCR as a public package; Salad pulls anonymously.
- Assets: the runpod-pilot local copy of the WAI checkpoint is CORRUPT (truncated 1.78GB, safetensors header check fails) - do not use. Production-true files are being re-fetched from the Modal volume into `salad/assets/`. Model delivery to Salad nodes is still an open design point (private store + token in container-group env via the credential surrogate is the leading option).
