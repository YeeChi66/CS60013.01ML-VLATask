#!/usr/bin/env bash
# Two more SayCan variants on Base / T2 / seeds 2250-2269:
#   inertia  - keep the current instruction unless a challenger beats it by 1.3x
#   two_term - SayCan's two factors, asked in one call
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_saycan_v2
CONFIG=config/eval_states_agent_reach_formal.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

curl -sf http://127.0.0.1:8001/ >/dev/null && echo "vlm ok" || { echo "VLM DOWN"; exit 1; }
"$OPENVLA" scripts/serve_openvla_ext.py --model "$BASE_MODEL" --dtype bf16 --port 8032 > "$OUT/server_base.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8032 >/dev/null && break; sleep 2; done
echo "server ready $(date +%T)"

run() {  # run <name> <extra args...>
  local name="$1"; shift
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8032 --model-label base \
    --planner saycan --tasks widowx_put_eggplant_in_basket --eval-config "$CONFIG" --episodes 20 \
    --plan-every 5 --output-dir "$OUT/$name" --no-video "$@" > "$OUT/$name.log" 2>&1
  echo "$name finished $(date +%T)"
}

CLIENTS=()
run base_t2_saycan_inertia --saycan-mode inertia --saycan-inertia 1.3 & CLIENTS+=($!)
run base_t2_saycan_two_term --saycan-mode two_term & CLIENTS+=($!)
wait "${CLIENTS[@]}"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT" --reference base_t2_saycan_inertia
