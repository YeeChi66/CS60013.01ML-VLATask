#!/usr/bin/env bash
# Geometry-derived skill parameters on v3 (Base was done in results/agent_reach_geom).
# Same fresh seeds 1150-1169 / 2250-2269.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_reach_geom_v3
CONFIG=config/eval_states_agent_reach_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla_ext.py --model "$V3_MODEL" --dtype bf16 --port 8028 > "$OUT/server_v3.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8028 >/dev/null && break; sleep 2; done
echo "server ready $(date +%T)"

"$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8028 --model-label v3 \
  --planner reach --tasks widowx_put_eggplant_in_basket --eval-config "$CONFIG" --episodes 20 \
  --reach-step 0.02 --output-dir "$OUT/v3_t2_reach_geom" --no-video > "$OUT/t2.log" 2>&1
echo "t2 finished $(date +%T)"

"$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8028 --model-label v3 \
  --planner reach --tasks widowx_spoon_on_towel --eval-config "$CONFIG" --episodes 20 \
  --reach-step 0.02 --output-dir "$OUT/v3_t1_reach_geom" --no-video > "$OUT/t1.log" 2>&1
echo "t1 finished $(date +%T)"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference v3_t2_reach_geom
