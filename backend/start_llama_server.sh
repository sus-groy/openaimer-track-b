why#!/usr/bin/env bash
# Start the local llama.cpp server with Gemma 3n E4B for OpenAImer Track B.
# Runs fully offline after the first download of the GGUF weights.
set -euo pipefail

LLAMA_BIN="${LLAMA_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_CTX="${LLAMA_CTX:-4096}"
LLAMA_MODEL="${LLAMA_MODEL:-bartowski/google_gemma-4-E4B-it-GGUF:Q8_0}"

if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "llama-server binary not found at $LLAMA_BIN" >&2
  exit 1
fi

echo "Starting llama-server → http://${LLAMA_HOST}:${LLAMA_PORT}  (model: ${LLAMA_MODEL})"
exec "$LLAMA_BIN" \
  -hf "$LLAMA_MODEL" \
  --host "$LLAMA_HOST" \
  --port "$LLAMA_PORT" \
  -c "$LLAMA_CTX" \
  --jinja
