#!/usr/bin/env bash
# Start, stop or check the local model server that sitegen uses (llama.cpp's llama-server).
#
#   scripts/local-llm.sh            start it (default) and wait until it's ready
#   scripts/local-llm.sh stop       stop it
#   scripts/local-llm.sh status     is it up?
#
# macOS:  runs llama-server natively on the Apple GPU (Metal). Install it once with: brew install llama.cpp
# Linux:  with an NVIDIA GPU and Docker, runs the ghcr.io/ggml-org/llama.cpp:server-cuda image;
#         otherwise runs a native llama-server if one is installed (CPU, slower).
#
# Settings (environment or .env), all optional:
#   LOCAL_MODEL_FILE  path to a .gguf on this computer (otherwise the model is downloaded once from Hugging Face)
#   LOCAL_MODEL_HF    Hugging Face repo:quant to download, default unsloth/Qwen3.5-4B-GGUF:Q5_K_M (about 3 GB)
#   LOCAL_LLM_PORT    default 8081 (matches the app's default LLM_BASE_URL)
#   LOCAL_LLM_CTX     context size in tokens, default 32768
# Written for the bash 3.2 that ships with macOS.

set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="sitegen-llm"
IMAGE="ghcr.io/ggml-org/llama.cpp:server-cuda"
RUN_DIR="$ROOT/output"
PID_FILE="$RUN_DIR/local-llm.pid"
LOG_FILE="$RUN_DIR/local-llm.log"

# Read LOCAL_* settings from .env unless they're already set in the environment.
env_value() {
  [ -f "$ROOT/.env" ] || return 0
  grep -E "^$1=" "$ROOT/.env" | tail -1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
}
MODEL_FILE="${LOCAL_MODEL_FILE:-$(env_value LOCAL_MODEL_FILE)}"
MODEL_HF="${LOCAL_MODEL_HF:-$(env_value LOCAL_MODEL_HF)}"
MODEL_HF="${MODEL_HF:-unsloth/Qwen3.5-4B-GGUF:Q5_K_M}"
PORT="${LOCAL_LLM_PORT:-$(env_value LOCAL_LLM_PORT)}"
PORT="${PORT:-8081}"
CTX="${LOCAL_LLM_CTX:-$(env_value LOCAL_LLM_CTX)}"
CTX="${CTX:-32768}"

# Same settings on every platform. --cache-ram 0 and --ctx-checkpoints 0 keep llama.cpp from caching
# prompts in system RAM (by default up to 8 GB), which once got the server killed for running out of memory.
COMMON_ARGS=(-ngl 99 -c "$CTX" -np 1 --cache-type-k q8_0 --cache-type-v q8_0 -fa on --jinja --reasoning-budget 0
             --no-mmproj --cache-ram 0 --ctx-checkpoints 0 --alias local-model)

health() { curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; }

wait_ready() {
  printf 'Loading the model'
  i=0
  while [ $i -lt 600 ]; do       # up to 10 minutes: the first start downloads the model
    if health; then echo; echo "Local model is ready at http://127.0.0.1:$PORT/v1"; return 0; fi
    printf '.'; sleep 1; i=$((i + 1))
  done
  echo; echo "The model server didn't become ready. Look at: $1" >&2
  return 1
}

use_docker() {
  [ "$(uname -s)" = "Linux" ] && command -v docker >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1
}


start_docker() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    docker start "$NAME" >/dev/null
  else
    if [ -n "$MODEL_FILE" ]; then
      MOUNT=(-v "$(dirname "$MODEL_FILE"):/models:ro"); MODEL=(-m "/models/$(basename "$MODEL_FILE")")
    else
      mkdir -p "$HOME/.cache/llama.cpp"
      MOUNT=(-v "$HOME/.cache/llama.cpp:/root/.cache/llama.cpp"); MODEL=(-hf "$MODEL_HF")
    fi
    docker run -d --name "$NAME" --restart unless-stopped --gpus all --memory 3g \
      -p "127.0.0.1:$PORT:8080" "${MOUNT[@]}" "$IMAGE" "${MODEL[@]}" --host 0.0.0.0 --port 8080 "${COMMON_ARGS[@]}" >/dev/null
  fi
  wait_ready "docker logs $NAME"
}

start_native() {
  if ! command -v llama-server >/dev/null 2>&1; then
    if [ "$(uname -s)" = "Darwin" ]; then
      echo "llama-server isn't installed. Install it with:  brew install llama.cpp" >&2
    else
      echo "llama-server isn't installed. Install llama.cpp (https://github.com/ggml-org/llama.cpp), or Docker with an NVIDIA GPU." >&2
    fi
    exit 1
  fi
  if [ -n "$MODEL_FILE" ]; then MODEL=(-m "$MODEL_FILE"); else MODEL=(-hf "$MODEL_HF"); fi
  mkdir -p "$RUN_DIR"
  nohup llama-server "${MODEL[@]}" --host 127.0.0.1 --port "$PORT" "${COMMON_ARGS[@]}" > "$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"
  wait_ready "$LOG_FILE"
}

case "${1:-start}" in
  start)
    if health; then echo "Local model is already running at http://127.0.0.1:$PORT/v1"; exit 0; fi
    if use_docker; then start_docker; else start_native; fi
    ;;
  stop)
    if use_docker && docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
      docker stop "$NAME" >/dev/null && echo "Stopped $NAME"
    elif [ -f "$PID_FILE" ] && kill "$(cat "$PID_FILE")" 2>/dev/null; then
      rm -f "$PID_FILE"; echo "Stopped the local model"
    else
      echo "The local model isn't running"
    fi
    ;;
  status)
    if health; then echo "Running at http://127.0.0.1:$PORT/v1"; else echo "Not running. Start it with: scripts/local-llm.sh"; exit 1; fi
    ;;
  *)
    echo "Usage: scripts/local-llm.sh [start|stop|status]" >&2; exit 2
    ;;
esac
