#!/usr/bin/env bash
# Reproduce the B-class formal comparison on THIS machine with the ORIGINAL server
# (scripts/serve_openvla.py, not the extended one), to check whether v3 still beats
# Base here. Seeds: 1110-1119 / 2210-2219, 10 per task, exactly the B-class setting.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_b_recheck
CONFIG=config/eval_states_b_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla.py --model "$BASE_MODEL" --port 8029 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
"$OPENVLA" scripts/serve_openvla.py --model "$V3_MODEL" --port 8030 > "$OUT/server_v3.log" 2>&1 &
PIDS+=($!)
for p in 8029 8030; do
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$p" >/dev/null && break; sleep 2; done
done
echo "servers ready $(date +%T)"

run() {  # run <port> <label> <dir>
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$1" --model-label "$2" \
    --planner flat --eval-config "$CONFIG" --episodes 10 --gripper-mode threshold \
    --output-dir "$OUT/$3" --no-video > "$OUT/$3.log" 2>&1
  echo "$3 finished $(date +%T)"
}
run 8029 base base & P1=$!
run 8030 v3   v3   & P2=$!
wait $P1 $P2
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base
