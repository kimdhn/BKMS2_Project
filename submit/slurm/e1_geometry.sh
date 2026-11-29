#!/usr/bin/env bash
# E1 (RQ1/RQ2): IP vs L2-reduced HNSW × efSearch, 20페이지. faiss CPU, 검색은 단일 스레드 (인덱스 빌드만 8 스레드)
# 사용: sbatch submit/slurm/e1_geometry.sh [Category]   (repo 루트에서). Slurm 없이: bash submit/bash/e1_geometry.sh [Category]
#SBATCH --job-name=e1_geometry
#SBATCH --partition=gpu
#SBATCH --nodelist=n02
#SBATCH --cpus-per-task=8
#SBATCH --mem=80GB
#SBATCH --time=48:00:00
#SBATCH --output=logs/%A_%x_out.log
#SBATCH --error=logs/%A_%x_error.log

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"
source setup/env.sh

python scripts/rq2_geometry.py "${1:-Beauty_and_Personal_Care}" --out "outputs/$SLURM_JOB_ID"
