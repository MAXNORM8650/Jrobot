#!/bin/bash
#SBATCH -A faculty-acc
#SBATCH -p faculty
#SBATCH --qos=hcqos
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --exclude=auh7-1b-gpu-185,auh7-1b-gpu-207
#SBATCH -o /vast/users/hisham.cholakkal/documents/WMJ/lerobot/logs/%x-%j.out
#SBATCH -e /vast/users/hisham.cholakkal/documents/WMJ/lerobot/logs/%x-%j.err

# Slurm wrapper for run_train_pusht_dp.sh — Diffusion Policy on PushT.
#
# Submit:
#   sbatch --job-name=pusht_dp lerobot/sbatch_train_pusht_dp.sh
# Override knobs:
#   sbatch --job-name=pusht_dp_s7 \
#          --export=ALL,SEED=7,STEPS=100000 \
#          lerobot/sbatch_train_pusht_dp.sh

set -uo pipefail
cd /vast/users/hisham.cholakkal/documents/WMJ/lerobot

# MIOpen kernel cache: keyed by GPU arch so jobs reuse autotune. The DP U-Net
# has many unique conv shapes — FIND_MODE=2 (FAST) still does shallow search
# (~30 min waterfall observed on 75072). FIND_MODE=4 (DYNAMIC_HYBRID) is
# heuristic-only, no search at all — start immediately, eat per-step slowdown.
export MIOPEN_FIND_MODE=4
export MIOPEN_FIND_ENFORCE=NONE      # skip find search entirely
export MIOPEN_DEBUG_DISABLE_FIND_DB=1 # don't even consult the find DB
export MIOPEN_USER_DB_PATH="/vast/users/hisham.cholakkal/tmp_dir/miopen_gfx90a_lerobot"
export MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_USER_DB_PATH}
mkdir -p "${MIOPEN_USER_DB_PATH}"

: "${HIP_VISIBLE_DEVICES:=0}"
export HIP_VISIBLE_DEVICES

mkdir -p logs

echo "[$(date -u)] launching run_train_pusht_dp.sh on $(hostname) GPU=$HIP_VISIBLE_DEVICES"
bash run_train_pusht_dp.sh
echo "[$(date -u)] exit=$?"
