#!/usr/bin/env bash
# E0 BPR 학습 (카테고리 하나): lr × reg 튜닝 → train+valid 재학습 → test HR@10, 임베딩 저장. GPU 필요
# 사용: sbatch submit/slurm/e0_train.sh <Category>   (repo 루트에서). Slurm 없이: bash submit/bash/e0_train.sh <Category>
#SBATCH --job-name=e0_train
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
source setup/env.sh

CATEGORY="${1:?usage: <script> <Category>}"
python scripts/train_bpr.py "$CATEGORY" --out "outputs/$SLURM_JOB_ID"
