#!/usr/bin/env bash
# Step 1-3 of the agent extension, on DEVELOPMENT seeds only (config/eval_states_b.json).
#   probe A: does v3 follow each grasp sub-instruction from the start? (metric: ever_grasped)
#   probe B: with the Oracle switching phases, which place / release wording works? (metric: success)
#   probe C: flat v3 on the same dev seeds, as the reference.
# Read results/agent_dev/*/episodes.csv, pick one wording per phase, write it into
# config/agent_plans.json and freeze that file before scripts/run_agent_formal.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
source scripts/agent_common.sh

DEV="config/eval_states_b.json"
OUT="results/agent_dev"
EPISODES="${EPISODES:-10}"
SPOON="widowx_spoon_on_towel"
EGG="widowx_put_eggplant_in_basket"

start_openvla "$V3_MODEL" v3

agent_eval --planner flat --model-label v3 --eval-config "$DEV" --episodes "$EPISODES" \
  --output-dir "$OUT/v3_flat" --no-video

probe_task() {
  local task="$1" short="$2"
  shift 2
  local grasps=() places=() releases=()
  mapfile -t grasps < <("$SIMPLER" -c "import json;print('\n'.join(json.load(open('config/agent_plans.json'))['probe_candidates']['$task']['grasp']))")
  mapfile -t places < <("$SIMPLER" -c "import json;print('\n'.join(json.load(open('config/agent_plans.json'))['probe_candidates']['$task']['place']))")
  mapfile -t releases < <("$SIMPLER" -c "import json;print('\n'.join(json.load(open('config/agent_plans.json'))['probe_candidates']['$task']['release']))")

  local i=0
  for text in "${grasps[@]}"; do
    agent_eval --planner fixed --instruction "$text" --model-label v3 --tasks "$task" \
      --eval-config "$DEV" --episodes "$EPISODES" --output-dir "$OUT/${short}_grasp_$i" --no-video
    echo "$text" > "$OUT/${short}_grasp_$i/instruction.txt"
    i=$((i + 1))
  done

  i=0
  for text in "${places[@]}"; do
    agent_eval --planner oracle --no-release --place-instruction "$text" --model-label v3 --tasks "$task" \
      --eval-config "$DEV" --episodes "$EPISODES" --output-dir "$OUT/${short}_place_$i" --no-video
    echo "$text" > "$OUT/${short}_place_$i/instruction.txt"
    i=$((i + 1))
  done

  i=0
  for text in "${releases[@]}"; do
    agent_eval --planner oracle --release-instruction "$text" --model-label v3 --tasks "$task" \
      --eval-config "$DEV" --episodes "$EPISODES" --output-dir "$OUT/${short}_release_$i" --no-video
    echo "$text" > "$OUT/${short}_release_$i/instruction.txt"
    i=$((i + 1))
  done
  agent_eval --planner oracle --release-mode primitive --model-label v3 --tasks "$task" \
    --eval-config "$DEV" --episodes "$EPISODES" --output-dir "$OUT/${short}_release_primitive" --no-video
  echo "primitive: hold still and open gripper" > "$OUT/${short}_release_primitive/instruction.txt"
}

probe_task "$SPOON" t1
probe_task "$EGG" t2

"$SIMPLER" scripts/summarize_agent.py --root "$OUT"
