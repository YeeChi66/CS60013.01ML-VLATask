#!/usr/bin/env bash
# Choose low-level inference settings on DEVELOPMENT seeds only (config/eval_states_agent_dev.json).
# Round 1 (v3, flat planner): precision {bf16, fp32} x gripper rule {threshold, latch}.
# Two servers run side by side on separate ports; each serves two clients, so four settings run in parallel.
# Results: results/agent_tune/*/episodes.csv and results/agent_tune/results.md
set -uo pipefail
cd "$(dirname "$0")/.."
[[ -f config/agent_env.local.sh ]] && source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OPENVLA="${OPENVLA:-/home/lizhenkai/anaconda3/envs/openvla/bin/python}"
SIMPLER="${SIMPLER:-/home/lizhenkai/anaconda3/envs/simpler_env/bin/python}"
V3_MODEL="${V3_MODEL:-models/openvla-7b-bridge-lora-v3}"
DEV=config/eval_states_agent_dev.json
OUT=results/agent_tune
EPISODES="${EPISODES:-20}"
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

serve() {  # serve <model> <dtype> <port>
  "$OPENVLA" scripts/serve_openvla_ext.py --model "$1" --dtype "$2" --port "$3" > "$OUT/server_$2_$3.log" 2>&1 &
  PIDS+=($!)
}
wait_ready() {
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$1" >/dev/null && return 0; sleep 2; done
  echo "server on $1 not ready" >&2; exit 1
}
run() {  # run <port> <name> <extra args...>
  local port="$1" name="$2"; shift 2
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$port" --model-label v3 \
    --eval-config "$DEV" --episodes "$EPISODES" --output-dir "$OUT/$name" --no-video "$@" \
    > "$OUT/$name.log" 2>&1
  echo "$name finished $(date +%T)"
}

serve "$V3_MODEL" bf16 8010
serve "$V3_MODEL" fp32 8011
wait_ready 8010; wait_ready 8011
echo "servers ready $(date +%T)"

CLIENTS=()
run 8010 v3_bf16_threshold --planner flat & CLIENTS+=($!)
run 8010 v3_bf16_latch --planner flat --gripper-mode latch & CLIENTS+=($!)
run 8011 v3_fp32_threshold --planner flat & CLIENTS+=($!)
run 8011 v3_fp32_latch --planner flat --gripper-mode latch & CLIENTS+=($!)
wait "${CLIENTS[@]}"

"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference v3_bf16_threshold
