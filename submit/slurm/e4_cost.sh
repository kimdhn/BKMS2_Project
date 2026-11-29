#!/usr/bin/env bash
# RQ3/RQ4: E1 또는 E3 run에서 같은 품질의 전략별 누적 비용, crossover, 기대 비용 → <run>/quality_<q>/ (pandas만)
# 사용: sbatch submit/slurm/e4_cost.sh outputs/<run> <quality>   (repo 루트에서). Slurm 없이: bash submit/bash/e4_cost.sh outputs/<run> <quality>
#SBATCH --job-name=e4_cost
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

RUN="${1:?usage: <script> outputs/<E1 or E3 run> <quality>}"
QUALITY="${2:?usage: <script> outputs/<E1 or E3 run> <quality>}"
python -u scripts/cost_at_quality.py "$RUN" --quality "$QUALITY"
