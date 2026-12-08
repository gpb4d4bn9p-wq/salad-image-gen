# Salad video line — buena Wan 2.2 I2V on SaladCloud (2026-12-08)

First step of the video programme approved by 和田 on 2026-12-08
(research basis: ../video_reconsider_20261206.md). Separate from the
SDXL image line: the `buena-sdxl` container group is NOT touched.

## Shape
- `Dockerfile` — CUDA 12.4 runtime + torch (cu124) + ComfyUI pinned
  v0.47.0 + the Salad Job Queue worker v0.7.0. No model files inside.
- `server.py` — FastAPI front end. At boot it downloads the Wan 2.2
  I2V-A14B FP8 weights (~39GB total: high/low-noise FP8 experts,
  Lightx2v 4-step LoRAs, umt5 FP8 encoder, Wan 2.1 VAE, CLIP Vision H)
  from the Comfy-Org HuggingFace repackaged repos into
  ComfyUI/models/*, then launches ComfyUI on 127.0.0.1:8188.
  POST / (queue entry) accepts {image_b64, prompt, negative_prompt,
  seed, width, height, length, fps, workflow?, output_put_url?} and
  returns the mp4 (base64 in the job output, or PUT to
  output_put_url). A job may carry a full ComfyUI API `workflow` to
  iterate on node graphs without rebuilding the image.
- `run.sh` — starts uvicorn, gates the queue worker on
  /health model_loaded=true (same pattern as the SDXL line).
- `build-video.yml` — GitHub Actions workflow (lives in the
  salad-image-gen repo at .github/workflows/build-video.yml); builds
  this directory as ghcr.io/gpb4d4bn9p-wq/salad-video-gen:latest.

## Salad resources (org buena-image-gen / project image-gen)
- Queue: `video-jobs`
- Container group: `buena-video` (RTX 3090 batch, $0.09/h while
  running, autostart off). Start/stop via
  POST .../containers/buena-video/start|stop.

## First run (2026-12-08)
- Keyframe: outputs/noel_hq_facial_20261208_final.png (ledger 4768)
  resized to 480x704, 81 frames @16fps (~5s), small-amplitude motion,
  3 seeds only, budget cap $1 of the prepaid Salad credit.
- Outputs: outputs/video_first/ (+ ffmpeg ping-pong loop versions).
