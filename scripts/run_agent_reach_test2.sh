#!/usr/bin/env bash
# Same paired T2 test after the lift-first fix (results in results/agent_reach2).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_reach2
CONFIG=config/eval_states_agent_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8018 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
"$OPENVLA" scripts/serve_openvla_ext.py --model "$V3_MODEL" --dtype bf16 --port 8019 > "$OUT/server_v3.log" 2>&1 &
PIDS+=($!)
for p in 8018 8019; do
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$p" >/dev/null && break; sleep 2; done
done
echo "servers ready $(date +%T)"

run() {  # run <port> <label> <dir>
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$1" --model-label "$2" \
    --planner reach --tasks widowx_put_eggplant_in_basket --eval-config "$CONFIG" --episodes 20 \
    --reach-lift 0.12 --reach-tol 0.03 --reach-step 0.02 \
    --output-dir "$OUT/$3" --no-video > "$OUT/$3.log" 2>&1
  echo "$3 finished $(date +%T)"
}
run 8018 base base_t2_reach2 & P1=$!
run 8019 v3 v3_t2_reach2 & P2=$!
wait $P1 $P2
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_t2_reach2
