#!/usr/bin/env bash
# E5: 첫 검색은 정확하게 (L2: E4가 품질 0.99로 고른 efSearch, IP: 1024), 보충 검색만 efSearch를 낮춘다 (L2·IP HNSW, B ∈ {1,2,4,5,10}, 20페이지).
#     faiss CPU, 검색은 단일 스레드 (인덱스 빌드만 8 스레드). E3 run에 E4 결과(quality_0.99/)가 있어야 한다.
# 사용: sbatch submit/slurm/exp5_page_ef.sh outputs/<E3 jobid> [Category ...]   (repo 루트에서). Slurm 없이: bash submit/bash/exp5_page_ef.sh
#SBATCH --job-name=exp5_page_ef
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
E3="${1:?usage: <script> outputs/<E3 jobid> [Category ...]}"; shift
OUT="outputs/$SLURM_JOB_ID"
bash setup/record_hardware.sh "$OUT"          # 노드 사양 → $OUT/hardware.txt

# 카테고리를 주지 않으면 세 카테고리를 차례대로 돈다. 출력은 $OUT/<Category>/
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books
for CATEGORY in "$@"; do
  python scripts/exp5_page_ef.py "$CATEGORY" --e3 "$E3/$CATEGORY" --quality 0.99 --out "$OUT/$CATEGORY"
done
