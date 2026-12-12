#!/usr/bin/env bash
# Formal run of the v2 planner design (grasp phase keeps the environment instruction).
# Same frozen seeds and low-level rules as the first formal run; results go to a
# separate directory so the two designs can be compared side by side.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_formal_v2
CONFIG=config/eval_states_agent_formal.json
EPISODES="${EPISODES:-20}"
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

start_server() {  # start_server <model> <port> <logfile>
  "$OPENVLA" scripts/serve_openvla_ext.py --model "$1" --dtype bf16 --port "$2" > "$OUT/$3" 2>&1 &
  PIDS+=($!)
}
wait_ready() {
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$1" >/dev/null && return 0; sleep 2; done
  echo "server on $1 not ready" >&2; exit 1
}
run_setting() {  # run_setting <port> <label> <dir> <args...>
  local port="$1" label="$2" name="$3"; shift 3
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$port" --model-label "$label" \
    --eval-config "$CONFIG" --episodes "$EPISODES" --gripper-mode threshold \
    --output-dir "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "$name finished $(date +%T)"
}

start_server "$BASE_MODEL" 8012 server_base.log
start_server "$V3_MODEL" 8013 server_v3.log
wait_ready 8012; wait_ready 8013
curl -sf http://127.0.0.1:8001/ >/dev/null && echo "vlm ok $(date +%T)" || echo "VLM DOWN"
echo "servers ready $(date +%T)"

CLIENTS=()
# v3: oracle, oracle + scripted release, VLM with debounced labels
run_setting 8013 v3 S2_v3_oracle      --planner oracle --grasp-env & CLIENTS+=($!)
run_setting 8013 v3 S2p_v3_oracle_prim --planner oracle --grasp-env --release-mode primitive & CLIENTS+=($!)
run_setting 8013 v3 S3_v3_vlm         --planner vlm --grasp-env --confirm 2 & CLIENTS+=($!)
# Base: same three planner variants
run_setting 8012 base S5_base_oracle       --planner oracle --grasp-env & CLIENTS+=($!)
run_setting 8012 base S5p_base_oracle_prim --planner oracle --grasp-env --release-mode primitive & CLIENTS+=($!)
run_setting 8012 base S4_base_vlm          --planner vlm --grasp-env --confirm 2 & CLIENTS+=($!)
wait "${CLIENTS[@]}"
echo "all settings finished $(date +%T)"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference S2_v3_oracle
