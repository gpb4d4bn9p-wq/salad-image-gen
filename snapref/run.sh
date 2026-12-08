#!/bin/sh
# SaladCloud entrypoint: run the ComfyUI shim and, once the model stack
# is downloaded and ComfyUI answers, the Job Queue worker. Gating the
# worker on model_loaded matters: the MOSS download is ~40GB, and a job
# that arrives mid-download would burn its retries on 503s.
PORT="${PORT:-8000}"
uvicorn comfy_server:app --host 0.0.0.0 --port "$PORT" &
while true; do
  H=$(curl -s "http://localhost:$PORT/health" || true)
  case "$H" in
    *'"model_loaded":true'*) break ;;
    *boot_error*) echo "boot failed: $H" >&2; exit 1 ;;
  esac
  sleep 10
done
echo "comfy stack ready, starting job queue worker"
exec /usr/local/bin/salad-http-job-queue-worker
