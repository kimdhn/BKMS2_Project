#!/usr/bin/env bash
# E0 BPR 학습: lr × reg 튜닝 → train+valid 재학습 → test HR@10, 임베딩 저장. GPU 필요
# 사용: bash submit/bash/exp0_train.sh [Category ...]   (repo 루트에서). sbatch 버전: submit/slurm/exp0_train.sh
# 출력 outputs/$JOB_ID/ (기본 local_<시각>), 로그 logs/<JOB_ID>_exp0_train_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_exp0_train_out.log") 2> >(tee "logs/${JOB_ID}_exp0_train_error.log" >&2)
OUT="outputs/$JOB_ID"
bash setup/record_hardware.sh "$OUT"          # 노드 사양 → $OUT/hardware.txt

# 인자가 없으면 세 카테고리를 차례대로 돈다. 출력은 $OUT/<Category>/
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books
for CATEGORY in "$@"; do
  python scripts/exp0_train.py "$CATEGORY" --out "$OUT/$CATEGORY"
done
