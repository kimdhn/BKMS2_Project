#!/usr/bin/env bash
# E3 (RQ3): prefetch B × efSearch (L2-reduced HNSW) + exact, 20페이지. faiss CPU, 검색은 단일 스레드 (인덱스 빌드만 8 스레드)
# 사용: bash submit/bash/exp3_prefetch.sh [Category ...]   (repo 루트에서). sbatch 버전: submit/slurm/exp3_prefetch.sh
# 출력 outputs/$JOB_ID/ (기본 local_<시각>), 로그 logs/<JOB_ID>_exp3_prefetch_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_exp3_prefetch_out.log") 2> >(tee "logs/${JOB_ID}_exp3_prefetch_error.log" >&2)
OUT="outputs/$JOB_ID"
bash setup/record_hardware.sh "$OUT"          # 노드 사양 → $OUT/hardware.txt

# 인자가 없으면 세 카테고리를 차례대로 돈다. 출력은 $OUT/<Category>/
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books
for CATEGORY in "$@"; do
  python scripts/exp3_prefetch.py "$CATEGORY" --out "$OUT/$CATEGORY"
done
