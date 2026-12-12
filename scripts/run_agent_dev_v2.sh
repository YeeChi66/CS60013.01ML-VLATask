#!/usr/bin/env bash
# Gate for the v2 planner design on DEVELOPMENT seeds: does keeping the environment
# instruction during the grasp phase recover the grasp rate, and does the scripted
# release add conversions? Short run (12 episodes per setting) - a smoke test, not a
# selection experiment.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source config/agent_env.local.sh
export TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
OUT=results/agent_dev_v2
DEV=config/eval_states_agent_dev.json
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

"$OPENVLA" scripts/serve_openvla_ext.py --model "$V3_MODEL" --dtype bf16 --port 8014 > "$OUT/server_v3.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8014 >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8001/ >/dev/null && echo "vlm ok" || echo "VLM DOWN"

run() {  # run <name> <extra args...>
  local name="$1"; shift
  "$SIMPLER" scripts/evaluate_openvla_agent.py --server http://127.0.0.1:8014 --model-label v3 \
    --eval-config "$DEV" --episodes 12 --output-dir "$OUT/$name" --no-video "$@" > "$OUT/$name.log" 2>&1
  echo "$name finished $(date +%T)"
}

CLIENTS=()
run dev_oracle_env      --planner oracle --grasp-env & CLIENTS+=($!)
run dev_oracle_env_prim --planner oracle --grasp-env --release-mode primitive & CLIENTS+=($!)
run dev_vlm_env         --planner vlm --grasp-env --confirm 2 & CLIENTS+=($!)
wait "${CLIENTS[@]}"
"$SIMPLER" scripts/summarize_agent.py --root "$OUT"
