#!/usr/bin/env bash
# Same pipeline as the repo's scripts/run_b_formal.sh (original serve_openvla.py +
# original evaluate_openvla_widowx.py), only the interpreter/model paths are local and
# the output goes to a new directory so the stored B-class results are not overwritten.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
# This machine's Vulkan loader only works with the EGL entry point; the repo's default
# config/nvidia_icd.json (libGLX) segfaults here. evaluate_openvla_widowx.py uses
# os.environ.setdefault, so sourcing this first is enough.
[[ -f config/agent_env.local.sh ]] && source config/agent_env.local.sh

OPENVLA="${OPENVLA:-/root/autodl-tmp/envs/openvla/bin/python}"
SIMPLER="${SIMPLER:-/root/autodl-tmp/envs/simpler_env/bin/python}"
BASE_MODEL="${BASE_MODEL:-/root/autodl-tmp/models/openvla-7b}"
V3_MODEL="${V3_MODEL:-/root/autodl-tmp/models/openvla-7b-bridge-lora-v3}"
CONFIG="config/eval_states_b_formal.json"
OUT_ROOT="${OUT_ROOT:-results/b_formal_recheck}"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

run_eval() {
  local model="$1" label="$2" output="$3"
  stop_server
  mkdir -p "$output"
  "$OPENVLA" scripts/serve_openvla.py --model "$model" --port 8000 &
  SERVER_PID=$!
  local ready=0
  for _ in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8000 >/dev/null; then ready=1; break; fi
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      echo "server exited before becoming ready for ${label}" >&2; exit 1
    fi
    sleep 2
  done
  [[ "${ready}" -eq 1 ]] || { echo "server failed to start for ${label}" >&2; exit 1; }
  echo "== ${label} eval start $(date +%T)"
  "$SIMPLER" scripts/evaluate_openvla_widowx.py \
    --episodes 10 --model-label "${label}" --eval-config "${CONFIG}" --output-dir "${output}"
  echo "== ${label} done $(date +%T)"
  stop_server
}

run_eval "$BASE_MODEL" base "${OUT_ROOT}/base"
run_eval "$V3_MODEL" final "${OUT_ROOT}/final"
echo "== all done $(date +%T)"
