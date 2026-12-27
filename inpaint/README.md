# Salad inpaint line — pinpoint-fix inpaint worker (2026-12-28)

Separate container group (**buena-inpaint**) + queue (**inpaint-jobs**)
carrying the house inpaint path, so "decisive cut + pinpoint fix"
(mole placement/removal, erasing LoRA-baked symbols) runs on Salad
instead of Modal. The mainline txt2img group (buena-sdxl / gen-jobs)
and the redraw group (buena-redraw / redraw-jobs) are untouched.

## What it does
- `server.py` = mainline salad/server.py + one addition: a
  StableDiffusionXLInpaintPipeline built from the base pipe's
  components at boot (the `inpaint_from` construction from
  per_char_pass.py), using the same base checkpoint
  (MODEL_URL / MODEL_NAME).
- Job fields added: `mask_image_b64`, `padding`
  (padding_mask_crop margin, default 48). A job with
  `mask_image_b64` + `init_image_b64` is routed to the inpaint
  pipe; everything else behaves exactly like the mainline server.
- The inpaint call mirrors the Modal caller (per_character_pass):
  sd_embed weighted embeddings cast to the UNet dtype, no
  guidance_scale passed (pipeline default), strength / steps /
  width / height (= res) / padding_mask_crop from the job.
  Fork defaults are the Modal inpaint defaults: strength 0.85,
  steps 30, res 1024, padding 48.
- Seed: this server takes the final generator seed as-is. Modal's
  per_character_pass derives seed + 101 * (i + 1) per character,
  so a single-character Modal run with seed S is reproduced here
  with seed S + 101.
- The canonical pinpoint-fix shape carries NO character LoRA.
  LoRA fields work as on the mainline (single / named multi), for
  jobs that do want adapters.

## Image
GHCR `ghcr.io/gpb4d4bn9p-wq/salad-image-gen:inpaint`, built by
`.github/workflows/build-inpaint.yml` (context = this directory).

## Operate
Group/queue live under org buena-image-gen / project image-gen.
Start/stop with the salad_api helper or a salad_ctl-style script
pointed at containers/buena-inpaint. Keep the group stopped when
not in use (batch priority, RTX 3090 class — same as the mainline).
Submit with `salad_inpaint_run.py <jobs.json>` (outputs land in
outputs/salad_<name>.png); recover one existing job with
`salad_inpaint_poll.py <job_id> <name>`.
