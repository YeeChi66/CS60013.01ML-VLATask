#!/usr/bin/env bash
# Formal agent run on the frozen seed list (config/eval_states_agent_formal.json).
# Two bf16 OpenVLA servers (Base on 8012, v3 on 8013) each serve three clients in
# parallel; the VLM planner uses the already-running Qwen2.5-VL server on 8001.
# Every setting uses the same low-level inference settings (GRIPPER_MODE, chosen on
# the development seeds) so that only the planner differs.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_formal
CONFIG=config/eval_states_agent_formal.json
EPISODES="${EPISODES:-20}"
GRIP="${GRIPPER_MODE:-latch}"
RELEASE_ARGS=${RELEASE_ARGS:-}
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
run_setting() {  # run_setting <port> <label> <dir> <planner args...>
  local port="$1" label="$2" name="$3"; shift 3
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$port" --model-label "$label" \
    --eval-config "$CONFIG" --episodes "$EPISODES" --gripper-mode "$GRIP" \
    --output-dir "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "$name finished $(date +%T)"
}

start_server "$BASE_MODEL" 8012 server_base.log
start_server "$V3_MODEL" 8013 server_v3.log
wait_ready 8012; wait_ready 8013
echo "servers ready $(date +%T) gripper=$GRIP"

CLIENTS=()
run_setting 8012 base S0_base_flat   --planner flat   & CLIENTS+=($!)
run_setting 8012 base S5_base_oracle --planner oracle $RELEASE_ARGS & CLIENTS+=($!)
run_setting 8012 base S4_base_vlm    --planner vlm    $RELEASE_ARGS & CLIENTS+=($!)
run_setting 8013 v3   S1_v3_flat     --planner flat   & CLIENTS+=($!)
run_setting 8013 v3   S2_v3_oracle   --planner oracle $RELEASE_ARGS & CLIENTS+=($!)
run_setting 8013 v3   S3_v3_vlm      --planner vlm    $RELEASE_ARGS & CLIENTS+=($!)
wait "${CLIENTS[@]}"
echo "all settings finished $(date +%T)"

"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference S1_v3_flat
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference S0_base_flat
