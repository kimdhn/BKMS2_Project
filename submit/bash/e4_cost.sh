#!/usr/bin/env bash
# RQ3/RQ4: E1 또는 E3 run에서 같은 품질의 전략별 누적 비용, crossover, 기대 비용 → <run>/quality_<q>/ (pandas만)
# 사용: bash submit/bash/e4_cost.sh outputs/<run> <quality>   (repo 루트에서). sbatch 버전: submit/slurm/e4_cost.sh
# 출력 outputs/$JOB_ID/ (기본 local_<시각>), 로그 logs/<JOB_ID>_cost_at_quality_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_e4_cost_out.log") 2> >(tee "logs/${JOB_ID}_e4_cost_error.log" >&2)

RUN="${1:?usage: <script> outputs/<E1 or E3 run> <quality>}"
QUALITY="${2:?usage: <script> outputs/<E1 or E3 run> <quality>}"
python -u scripts/cost_at_quality.py "$RUN" --quality "$QUALITY"
