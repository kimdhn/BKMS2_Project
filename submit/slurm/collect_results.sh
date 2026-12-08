#!/usr/bin/env bash
# E1, E3, E4 (와 E5) 출력을 results/에 RQ별로 모으고, run이 기록한 노드 사양을 results/hardware.md에 적는다 (pandas만)
# 사용: sbatch submit/slurm/collect_results.sh outputs/<E1 jobid> outputs/<E3 jobid> [outputs/<E5 run>]   (repo 루트에서). Slurm 없이: bash submit/bash/collect_results.sh
#SBATCH --job-name=collect_results
#SBATCH --partition=gpu
#SBATCH --nodelist=n02
#SBATCH --cpus-per-task=2
#SBATCH --mem=80GB
#SBATCH --time=48:00:00
#SBATCH --output=logs/%A_%x_out.log
#SBATCH --error=logs/%A_%x_error.log

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"
source setup/env.sh

E1="${1:?usage: <script> outputs/<E1 jobid> outputs/<E3 jobid>}"
E3="${2:?usage: <script> outputs/<E1 jobid> outputs/<E3 jobid>}"
E5="${3:-}"
python -u scripts/collect_results.py --e1 "$E1" --e3 "$E3" ${E5:+--e5 "$E5"}
