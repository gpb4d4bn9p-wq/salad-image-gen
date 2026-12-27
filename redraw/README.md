# Salad redraw line — GEN-017 manga redraw worker (2026-12-27)

Separate container group (**buena-redraw**) + queue (**redraw-jobs**)
carrying only the GEN-017 redraw step, so it runs on Salad instead of
Modal. The mainline txt2img group (buena-sdxl / gen-jobs) is untouched.

## What it does
- `server.py` = mainline salad/server.py + one addition: a
  StableDiffusionXLControlNetImg2ImgPipeline with
  `xinsir/controlnet-canny-sdxl-1.0` (fp16, VAE slicing), built at
  boot from the same base checkpoint (MODEL_URL / MODEL_NAME).
- Job fields added: `control_image_b64`, `control_scale`
  (default 0.7). A job with `control_image_b64` + `init_image_b64`
  is routed to the ControlNet img2img pipe; everything else behaves
  exactly like the mainline server.
- GEN-017 redraw job shape: init = ink PNG, control = line guide,
  strength 0.55, control_scale 0.7, steps 30, CFG 6.0, plain prompt,
  loras = [{ILL char, 0.65}, {lineart_ill, 0.7}] (models-v2 URLs).

## Image
GHCR `ghcr.io/gpb4d4bn9p-wq/salad-image-gen:redraw`, built by
`.github/workflows/build-redraw.yml` (context = this directory).

## Operate
Group/queue live under org buena-image-gen / project image-gen.
Start/stop with the salad_api helper or a salad_ctl-style script
pointed at containers/buena-redraw. Keep the group stopped when not
in use (batch priority, RTX 3090 class — same as the mainline).
