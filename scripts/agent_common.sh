#!/usr/bin/env bash
# Shared helpers for the agent extension scripts. Source, do not run.
# Paths follow scripts/run_b_formal.sh; override them through the environment, or put
# machine-specific exports (OPENVLA, SIMPLER, VK_ICD_FILENAMES, ...) in config/agent_env.local.sh.

if [[ -f "${AGENT_ENV_FILE:-config/agent_env.local.sh}" ]]; then
  source "${AGENT_ENV_FILE:-config/agent_env.local.sh}"
fi

OPENVLA="${OPENVLA:-/home/lizhenkai/anaconda3/envs/openvla/bin/python}"
SIMPLER="${SIMPLER:-/home/lizhenkai/anaconda3/envs/simpler_env/bin/python}"
BASE_MODEL="${BASE_MODEL:-models/openvla-7b}"
V3_MODEL="${V3_MODEL:-models/openvla-7b-bridge-lora-v3}"
OPENVLA_PORT="${OPENVLA_PORT:-8000}"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

# start_openvla <model_dir> <label>
start_openvla() {
  local model="$1" label="$2"
  stop_server
  "$OPENVLA" scripts/serve_openvla.py --model "$model" --port "$OPENVLA_PORT" &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${OPENVLA_PORT}" >/dev/null; then
      echo "openvla server ready for ${label}"
      return 0
    fi
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      echo "server exited before becoming ready for ${label}" >&2
      exit 1
    fi
    sleep 2
  done
  echo "server failed to start for ${label}" >&2
  exit 1
}

# agent_eval <args passed to evaluate_openvla_agent.py>
agent_eval() {
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:${OPENVLA_PORT}" "$@"
}

require_vlm() {
  local url="${VLM_BASE_URL:-http://127.0.0.1:8001/v1}"
  if ! curl -sf "${url%/v1}" >/dev/null && ! curl -sf "${url}/models" >/dev/null; then
    echo "VLM endpoint ${url} is not reachable; start scripts/serve_vlm.py first" >&2
    exit 1
  fi
}
