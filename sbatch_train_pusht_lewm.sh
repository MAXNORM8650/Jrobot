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

# Slurm wrapper for run_train_pusht_lewm.sh — LeWM on PushT.
#
# Submit:
#   sbatch --job-name=pusht_lewm lerobot/sbatch_train_pusht_lewm.sh
# Override knobs:
#   sbatch --job-name=pusht_lewm_s7 \
#          --export=ALL,SEED=7,STEPS=100000 \
#          lerobot/sbatch_train_pusht_lewm.sh

set -uo pipefail
cd /vast/users/hisham.cholakkal/documents/WMJ/lerobot

# MIOpen cache. The earlier shared cache (miopen_gfx90a_lerobot/) hit
# SQLite-WAL conflicts from concurrent jobs and started returning
# miopenStatusInternalError. To avoid that without paying full re-autotune
# every job, we use a single stable path (miopen_node_lewm) and trust
# that only ONE training job is using it at a time. Set FRESH_CACHE=1 to
# wipe it before the run (e.g. after corruption or after a code change
# that needs different kernels).
: "${CACHE_TAG:=lewm}"            # override to isolate parallel variants
export MIOPEN_USER_DB_PATH="/vast/users/hisham.cholakkal/tmp_dir/miopen_node_${CACHE_TAG}"
export MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_USER_DB_PATH}
if [ "${FRESH_CACHE:-0}" = "1" ]; then
    echo "  FRESH_CACHE=1 → wiping ${MIOPEN_USER_DB_PATH}"
    rm -rf "${MIOPEN_USER_DB_PATH}"
fi
mkdir -p "${MIOPEN_USER_DB_PATH}"

: "${HIP_VISIBLE_DEVICES:=0}"
export HIP_VISIBLE_DEVICES

mkdir -p logs

echo "[$(date -u)] launching run_train_pusht_lewm.sh on $(hostname) GPU=$HIP_VISIBLE_DEVICES"
bash run_train_pusht_lewm.sh ${EXTRA:-}
echo "[$(date -u)] exit=$?"
