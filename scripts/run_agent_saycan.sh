#!/usr/bin/env bash
# Mini SayCan on Base, T2, fresh formal seeds (2250-2269).
# Compare with flat 3/20 and reach 12/20 on the same seeds.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_saycan
CONFIG=config/eval_states_agent_reach_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

curl -sf http://127.0.0.1:8001/ >/dev/null && echo "vlm ok" || { echo "VLM DOWN"; exit 1; }
"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8031 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8031 >/dev/null && break; sleep 2; done
echo "server ready $(date +%T)"

"$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8031 --model-label base \
  --planner saycan --tasks widowx_put_eggplant_in_basket --eval-config "$CONFIG" --episodes 20 \
  --plan-every 5 --output-dir "$OUT/base_t2_saycan" --no-video > "$OUT/base_t2_saycan.log" 2>&1
echo "finished $(date +%T)"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_t2_saycan
