#!/bin/sh
# SaladCloud entrypoint: run the inference server and, once the model
# is loaded, the Job Queue worker (which feeds jobs to POST /).
# Gating the worker on model_loaded matters: the worker takes jobs as
# soon as it runs, and a job that arrives while the checkpoint is still
# downloading would burn its retries on 503s.
PORT="${PORT:-8000}"
uvicorn server:app --host 0.0.0.0 --port "$PORT" &
while true; do
  H=$(curl -s "http://localhost:$PORT/health" || true)
  case "$H" in
    *'"model_loaded":true'*) break ;;
    *boot_error*) echo "model boot failed: $H" >&2; exit 1 ;;
  esac
  sleep 5
done
echo "model ready, starting job queue worker"
exec /usr/local/bin/salad-http-job-queue-worker
