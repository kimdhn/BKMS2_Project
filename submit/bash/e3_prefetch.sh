#!/usr/bin/env bash
# E3 (RQ3): prefetch B × efSearch (L2-reduced HNSW) + exact, 20페이지. faiss CPU, 검색은 단일 스레드 (인덱스 빌드만 8 스레드)
# 사용: bash submit/bash/e3_prefetch.sh [Category]   (repo 루트에서). sbatch 버전: submit/slurm/e3_prefetch.sh
# 출력 outputs/$JOB_ID/ (기본 local_<시각>), 로그 logs/<JOB_ID>_rq3_prefetch_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_e3_prefetch_out.log") 2> >(tee "logs/${JOB_ID}_e3_prefetch_error.log" >&2)

python scripts/rq3_prefetch.py "${1:-Beauty_and_Personal_Care}" --out "outputs/$JOB_ID"
