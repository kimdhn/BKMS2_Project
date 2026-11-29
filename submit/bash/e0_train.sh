#!/usr/bin/env bash
# E0 BPR 학습 (카테고리 하나): lr × reg 튜닝 → train+valid 재학습 → test HR@10, 임베딩 저장. GPU 필요
# 사용: bash submit/bash/e0_train.sh <Category>   (repo 루트에서). sbatch 버전: submit/slurm/e0_train.sh
# 출력 outputs/$JOB_ID/ (기본 local_<시각>), 로그 logs/<JOB_ID>_train_bpr_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_e0_train_out.log") 2> >(tee "logs/${JOB_ID}_e0_train_error.log" >&2)

CATEGORY="${1:?usage: <script> <Category>}"
python scripts/train_bpr.py "$CATEGORY" --out "outputs/$JOB_ID"
