#!/usr/bin/env bash
# VLM-gated release, second attempt: check every control step (the first run checked
# every 5 steps and arrived with only one check left, so the two-vote confirm never
# fired). Same seeds and skill parameters as base_reach2.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_reach_vlm2
CONFIG=config/eval_states_agent_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

curl -sf http://127.0.0.1:8001/ >/dev/null && echo "vlm ok" || { echo "VLM DOWN"; exit 1; }
"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8025 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8025 >/dev/null && break; sleep 2; done
echo "server ready $(date +%T)"

"$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8025 --model-label base \
  --planner reach --reach-gate vlm --vlm-confirm 2 --plan-every 1 \
  --tasks widowx_put_eggplant_in_basket --eval-config "$CONFIG" --episodes 20 \
  --reach-lift 0.12 --reach-tol 0.03 --reach-step 0.02 \
  --output-dir "$OUT/base_t2_reach_vlm2" --no-video > "$OUT/base_t2_reach_vlm2.log" 2>&1
echo "finished $(date +%T)"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_t2_reach_vlm2
