#!/bin/bash
# Serve Gemma 4 E2B on this laptop's CPU (i7-1360P, no GPU) with llama.cpp's OpenAI-compatible server.
#   ./serve.sh            port 8090; stops a llama-server this script started before
# The model is xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf: Google's QAT Q4_0 weights repacked into
# a GGUF on their trained grid, embeddings included. Binary, model path and thread counts come
# from the gemma4-dev rig local-llamacpp-i71360p-2b-q4_0 (its tpu.env); sampling is Gemma 4's
# generation_config (temperature 1.0, top-k 64, top-p 0.95), and thinking is off.
set -eu
ENV=${RIG_ENV:-$HOME/gemma4-dev/local-llamacpp-i71360p-2b-q4_0/tpu.env}
get() { grep "^$1=" "$ENV" | cut -d= -f2- | tr -d '"'; }
CTX=${CTX:-16384}
PORT=${PORT:-$(get PORT)}
exec env CUDA_VISIBLE_DEVICES= "$(get LLAMA_SERVER_BIN)" -m "$(get MODEL_PATH)" --alias gemma-4-e2b \
  --host 127.0.0.1 --port "$PORT" -ngl 0 -c "$CTX" -fa "$(get FLASH_ATTENTION)" \
  -t "$(get THREADS)" -tb "$(get THREADS_BATCH)" --parallel 1 \
  --jinja --reasoning off --metrics --temp 1.0 --top-k 64 --top-p 0.95
