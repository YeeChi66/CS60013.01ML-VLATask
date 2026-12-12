#!/usr/bin/env bash
# Geometry-derived skill parameters: carry height = target top + object half height + 6 cm,
# tolerance = 1/4 of the target's smaller side. Same seeds as base_reach2 (12/20) for
# a like-for-like comparison.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_reach_geom
CONFIG=config/eval_states_agent_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8027 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8027 >/dev/null && break; sleep 2; done
echo "server ready $(date +%T)"

"$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8027 --model-label base \
  --planner reach --tasks widowx_put_eggplant_in_basket --eval-config "$CONFIG" --episodes 20 \
  --reach-step 0.02 --output-dir "$OUT/base_t2_reach_geom" --no-video > "$OUT/t2.log" 2>&1
echo "t2 finished $(date +%T)"

"$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8027 --model-label base \
  --planner reach --tasks widowx_spoon_on_towel --eval-config "$CONFIG" --episodes 20 \
  --reach-step 0.02 --output-dir "$OUT/base_t1_reach_geom" --no-video > "$OUT/t1.log" 2>&1
echo "t1 finished $(date +%T)"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_t2_reach_geom
