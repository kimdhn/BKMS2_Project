#!/usr/bin/env bash
# E3 (RQ3): prefetch B × efSearch (L2-reduced HNSW) + exact, 20페이지. faiss CPU, 검색은 단일 스레드 (인덱스 빌드만 8 스레드)
# 사용: sbatch submit/slurm/exp3_prefetch.sh [Category ...]   (repo 루트에서). Slurm 없이: bash submit/bash/exp3_prefetch.sh
#SBATCH --job-name=exp3_prefetch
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
OUT="outputs/$SLURM_JOB_ID"
bash setup/record_hardware.sh "$OUT"          # 노드 사양 → $OUT/hardware.txt

# 인자가 없으면 세 카테고리를 차례대로 돈다. 출력은 $OUT/<Category>/
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books
for CATEGORY in "$@"; do
  python scripts/exp3_prefetch.py "$CATEGORY" --out "$OUT/$CATEGORY"
done
