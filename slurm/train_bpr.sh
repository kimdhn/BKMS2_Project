#!/usr/bin/env bash
# BPR 학습 (카테고리 하나): lr 튜닝 → train+valid 재학습 → test HR@10, 임베딩 저장
# 사용: sbatch slurm/train_bpr.sh <Category>   (repo 루트에서)
#SBATCH --job-name=train_bpr
#SBATCH --partition=gpu
#SBATCH --nodelist=n02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80GB
#SBATCH --time=48:00:00
#SBATCH --output=logs/%A_%x_out.log
#SBATCH --error=logs/%A_%x_error.log

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-bkms}"

CATEGORY="${1:?usage: sbatch slurm/train_bpr.sh <Category>}"
python scripts/train_bpr.py "$CATEGORY" --out "outputs/$SLURM_JOB_ID"
