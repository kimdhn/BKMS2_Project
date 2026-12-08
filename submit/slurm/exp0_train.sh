#!/usr/bin/env bash
# E0 BPR 학습: lr × reg 튜닝 → train+valid 재학습 → test HR@10, 임베딩 저장. GPU 필요
# 사용: sbatch submit/slurm/exp0_train.sh [Category ...]   (repo 루트에서). Slurm 없이: bash submit/bash/exp0_train.sh
#SBATCH --job-name=exp0_train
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
OUT="outputs/$SLURM_JOB_ID"
bash setup/record_hardware.sh "$OUT"          # 노드 사양 → $OUT/hardware.txt

# 인자가 없으면 세 카테고리를 차례대로 돈다. 출력은 $OUT/<Category>/
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books
for CATEGORY in "$@"; do
  python scripts/exp0_train.py "$CATEGORY" --out "$OUT/$CATEGORY"
done
