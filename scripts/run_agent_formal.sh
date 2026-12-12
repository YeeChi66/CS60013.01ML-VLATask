#!/usr/bin/env bash
# Formal agent extension run on config/eval_states_agent_formal.json (seeds 1120-1139, 2220-2239).
# Run only after config/agent_plans.json and the VLM prompt are frozen on dev seeds.
# Each OpenVLA model is served in its own process; planners run client-side, so
# every planner setting of one model reuses that model's server.
#
# Settings: S0 base/flat  S1 v3/flat  S2 v3/oracle  S3 v3/vlm  [S4 base/vlm  S5 base/oracle]
# WITH_BASE_AGENT=1 adds S4 and S5 (the 2x2 design). SKIP_VLM=1 runs only S0-S2.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
source scripts/agent_common.sh

CONFIG="config/eval_states_agent_formal.json"
OUT="results/agent_formal"
EPISODES="${EPISODES:-20}"
PLAN_EVERY="${PLAN_EVERY:-5}"
RELEASE_ARGS=(${RELEASE_ARGS:-})   # e.g. RELEASE_ARGS="--release-mode primitive" or "--no-release"

if [[ "${SKIP_VLM:-0}" != "1" ]]; then
  require_vlm
fi

common=(--eval-config "$CONFIG" --episodes "$EPISODES" --plan-every "$PLAN_EVERY")

start_openvla "$BASE_MODEL" base
agent_eval --planner flat --model-label base "${common[@]}" --output-dir "$OUT/S0_base_flat"
if [[ "${WITH_BASE_AGENT:-0}" == "1" ]]; then
  agent_eval --planner oracle --model-label base "${common[@]}" "${RELEASE_ARGS[@]}" --output-dir "$OUT/S5_base_oracle"
  if [[ "${SKIP_VLM:-0}" != "1" ]]; then
    agent_eval --planner vlm --model-label base "${common[@]}" "${RELEASE_ARGS[@]}" --output-dir "$OUT/S4_base_vlm"
  fi
fi

start_openvla "$V3_MODEL" v3
agent_eval --planner flat --model-label v3 "${common[@]}" --output-dir "$OUT/S1_v3_flat"
agent_eval --planner oracle --model-label v3 "${common[@]}" "${RELEASE_ARGS[@]}" --output-dir "$OUT/S2_v3_oracle"
if [[ "${SKIP_VLM:-0}" != "1" ]]; then
  agent_eval --planner vlm --model-label v3 "${common[@]}" "${RELEASE_ARGS[@]}" --output-dir "$OUT/S3_v3_vlm"
fi
stop_server

"$SIMPLER" scripts/summarize_agent.py --root "$OUT"
