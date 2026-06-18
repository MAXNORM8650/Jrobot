#!/bin/bash
# Train LeWM (world model + CEM) on PushT via LeRobot — as a baseline for our
# LeWM subgoal-MPC results.
#
# What we train against:
#   dataset = lerobot/pusht          (LeRobot v3 PushT, on HF)
#   policy  = diffusion              (Diffusion Policy, the field default)
#   env     = none                   (skip env-eval; gym-pusht not installed)
#
# After training, evaluate the final ckpt with either:
#   - lerobot-eval (needs `uv pip install gym-pusht`), OR
#   - our own long_horizon driver (treat DP as a different policy class).
#
# Usage:
#   ./lerobot/run_train_pusht_lewm.sh                       # default run
#   STEPS=50000 BATCH=128 ./lerobot/run_train_pusht_lewm.sh # shorter ablation
#   SEED=7 ./lerobot/run_train_pusht_lewm.sh                # different seed

set -uo pipefail
cd "$(dirname "$0")"

: "${SEED:=42}"
: "${STEPS:=2000}"      # smoke run — bump to 200000 for full training
: "${BATCH:=32}"        # smaller than ACT (LeWM has 192-dim ViT-tiny + heavy predictor)
: "${LOG_FREQ:=50}"
: "${SAVE_FREQ:=1000}"
: "${EVAL_FREQ:=0}"     # 0 disables env-based eval (gym-pusht not installed)
: "${RUN_NAME:=pusht_lewm_seed${SEED}}"
: "${OUTPUT_DIR:=outputs/${RUN_NAME}}"
: "${RESUME:=false}"

# Clear stale output_dir from a failed earlier launch (LeRobot trainer refuses
# to overwrite). To resume an in-progress run, set RESUME=true and we'll
# preserve the dir.
if [ "${RESUME}" = "true" ]; then
    echo "  RESUME=true — preserving existing ${OUTPUT_DIR}"
else
    rm -rf "${OUTPUT_DIR}" 2>/dev/null
fi

# Use the existing maxnorm HF cache (already has the LeRobot pusht repo cached
# if previously pulled; otherwise will download on first run).
export HF_HOME=/vast/users/hisham.cholakkal/documents/cachepath/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

# torchcodec needs ffmpeg shared libs. Compute nodes only have partial FFmpeg
# 4 (missing libavutil.so.56, libavdevice.so.58), so we ship our own via PyAV:
# the `av` wheel bundles complete FFmpeg-7 libs under site-packages/av.libs/
# with hash suffixes; we keep bare-name symlinks (libavutil.so.59, etc.) in
# that dir and point the loader there.
export LD_LIBRARY_PATH="$(pwd)/.venv/lib/python3.12/site-packages/av.libs:${LD_LIBRARY_PATH:-}"

source .venv/bin/activate

echo "=== LeWM (world model + CEM) on PushT (LeRobot baseline) ==="
echo "  dataset    = lerobot/pusht"
echo "  policy     = lewm (JEPA + FD-Taylor)"
echo "  steps      = ${STEPS}  batch=${BATCH}  seed=${SEED}"
echo "  log_freq   = ${LOG_FREQ}  save_freq=${SAVE_FREQ}  eval_freq=${EVAL_FREQ}"
echo "  output_dir = ${OUTPUT_DIR}"
echo

lerobot-train \
    --dataset.repo_id=lerobot/pusht \
    --policy.type=lewm \
    --policy.push_to_hub=false \
    --output_dir="${OUTPUT_DIR}" \
    --job_name="${RUN_NAME}" \
    --seed="${SEED}" \
    --steps="${STEPS}" \
    --batch_size="${BATCH}" \
    --log_freq="${LOG_FREQ}" \
    --save_freq="${SAVE_FREQ}" \
    --eval_freq="${EVAL_FREQ}" \
    --wandb.enable=true \
    --wandb.project=lewm-baselines \
    --wandb.notes="LeWM baseline for LeWM long-horizon comparison" \
    "$@"
