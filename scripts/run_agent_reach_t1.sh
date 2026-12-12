#!/usr/bin/env bash
# Same reach test on T1 (spoon on towel): flat baseline is Base 2/20 (10 grasps)
# and v3 0/20 (2 grasps).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_reach_t1
CONFIG=config/eval_states_agent_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8020 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
"$OPENVLA" scripts/serve_openvla_ext.py --model "$V3_MODEL" --dtype bf16 --port 8021 > "$OUT/server_v3.log" 2>&1 &
PIDS+=($!)
for p in 8020 8021; do
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$p" >/dev/null && break; sleep 2; done
done
echo "servers ready $(date +%T)"

run() {
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server "http://127.0.0.1:$1" --model-label "$2" \
    --planner reach --tasks widowx_spoon_on_towel --eval-config "$CONFIG" --episodes 20 \
    --reach-lift 0.12 --reach-tol 0.03 --reach-step 0.02 \
    --output-dir "$OUT/$3" --no-video > "$OUT/$3.log" 2>&1
  echo "$3 finished $(date +%T)"
}
run 8020 base base_t1_reach & P1=$!
run 8021 v3 v3_t1_reach & P2=$!
wait $P1 $P2
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_t1_reach
