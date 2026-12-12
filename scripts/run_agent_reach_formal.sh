#!/usr/bin/env bash
# Formal run of the scripted reach primitive on a fresh seed block
# (config/eval_states_agent_reach_formal.json: 1150-1169, 2250-2269).
# Four settings: Base/v3 x flat/reach, same low-level rules, 20 episodes per task.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_reach_formal
CONFIG=config/eval_states_agent_reach_formal.json
EPISODES="${EPISODES:-20}"
REACH_ARGS="--reach-lift 0.12 --reach-tol 0.03 --reach-step 0.02"
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8022 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
"$OPENVLA" scripts/serve_openvla_ext.py --model "$V3_MODEL" --dtype bf16 --port 8023 > "$OUT/server_v3.log" 2>&1 &
PIDS+=($!)
for p in 8022 8023; do
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$p" >/dev/null && break; sleep 2; done
done
echo "servers ready $(date +%T)"

run() {  # run <port> <label> <dir> <planner args...>
  local port="$1" label="$2" name="$3"; shift 3
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$port" --model-label "$label" \
    --eval-config "$CONFIG" --episodes "$EPISODES" --gripper-mode threshold \
    --output-dir "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "$name finished $(date +%T)"
}

CLIENTS=()
run 8022 base base_flat  --planner flat & CLIENTS+=($!)
run 8022 base base_reach --planner reach $REACH_ARGS & CLIENTS+=($!)
run 8023 v3   v3_flat    --planner flat & CLIENTS+=($!)
run 8023 v3   v3_reach   --planner reach $REACH_ARGS & CLIENTS+=($!)
wait "${CLIENTS[@]}"
echo "all finished $(date +%T)"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_flat
