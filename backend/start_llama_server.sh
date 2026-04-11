#!/usr/bin/env bash
# Start the local llama.cpp server with Gemma 3n E4B for OpenAImer Track B.
# Runs fully offline after the first download of the GGUF weights.
set -euo pipefail

LLAMA_BIN="${LLAMA_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_CTX="${LLAMA_CTX:-4096}"
# Use most physical cores for faster CPU generation. Override with LLAMA_THREADS.
LLAMA_THREADS="${LLAMA_THREADS:-$(nproc)}"
# Point directly at the already-downloaded Q8_0 gguf to skip HF re-download
# after llama.cpp's new cache-location migration. Override with LLAMA_MODEL_FILE
# or LLAMA_MODEL (HF id) to use the -hf path.
LLAMA_MODEL_FILE="${LLAMA_MODEL_FILE:-$HOME/.cache/llama.cpp/bartowski_google_gemma-4-E4B-it-GGUF_google_gemma-4-E4B-it-Q8_0.gguf}"
LLAMA_MODEL="${LLAMA_MODEL:-}"

if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "llama-server binary not found at $LLAMA_BIN" >&2
  exit 1
fi

if [[ -n "$LLAMA_MODEL" ]]; then
  echo "Starting llama-server → http://${LLAMA_HOST}:${LLAMA_PORT}  (hf model: ${LLAMA_MODEL}, threads: ${LLAMA_THREADS})"
  exec "$LLAMA_BIN" \
    -hf "$LLAMA_MODEL" \
    --host "$LLAMA_HOST" \
    --port "$LLAMA_PORT" \
    -c "$LLAMA_CTX" \
    -t "$LLAMA_THREADS" \
    --jinja
else
  if [[ ! -f "$LLAMA_MODEL_FILE" ]]; then
    echo "Model gguf not found at $LLAMA_MODEL_FILE" >&2
    echo "Set LLAMA_MODEL_FILE to the local .gguf path or LLAMA_MODEL to an HF id." >&2
    exit 1
  fi
  echo "Starting llama-server → http://${LLAMA_HOST}:${LLAMA_PORT}  (local: ${LLAMA_MODEL_FILE}, threads: ${LLAMA_THREADS})"
  exec "$LLAMA_BIN" \
    -m "$LLAMA_MODEL_FILE" \
    --host "$LLAMA_HOST" \
    --port "$LLAMA_PORT" \
    -c "$LLAMA_CTX" \
    -t "$LLAMA_THREADS" \
    --jinja
fi
