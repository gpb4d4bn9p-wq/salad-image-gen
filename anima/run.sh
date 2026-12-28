#!/bin/sh
# SaladCloud entrypoint for the Anima line:
#   1. download the Anima model files into the ComfyUI tree
#   2. start ComfyUI headless on 127.0.0.1:8188 (log -> $COMFY_LOG)
#   3. start the shim (uvicorn) on $PORT
#   4. once /health says model_loaded, start the Job Queue worker
# Gating the worker on readiness matters: the worker takes jobs as
# soon as it runs, and a job that arrives while models are still
# downloading would burn its retries on 503s.
PORT="${PORT:-8000}"
COMFY_DIR="${COMFY_DIR:-/opt/ComfyUI}"
COMFY_LOG="${COMFY_LOG:-/tmp/comfy.log}"

python3 /app/download_models.py || { echo "model download failed" >&2; exit 1; }

cd "$COMFY_DIR" && nohup python3 main.py --listen 127.0.0.1 --port 8188 \
    --disable-auto-launch > "$COMFY_LOG" 2>&1 &
cd /app
uvicorn server:app --host 0.0.0.0 --port "$PORT" &
while true; do
  H=$(curl -s "http://localhost:$PORT/health" || true)
  case "$H" in
    *'"model_loaded":true'*) break ;;
    *boot_error*) echo "model boot failed: $H" >&2; exit 1 ;;
  esac
  sleep 5
done
echo "anima worker ready, starting job queue worker"
exec /usr/local/bin/salad-http-job-queue-worker
