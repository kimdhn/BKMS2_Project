#!/usr/bin/env bash
# E4 (RQ3/RQ4): E1 또는 E3 run에서 같은 품질의 전략별 누적 비용, crossover, 기대 비용 → <run>/quality_<q>/ (pandas만)
# 사용: bash submit/bash/exp4_cost.sh [outputs/<run> ...]   (repo 루트에서). sbatch 버전: submit/slurm/exp4_cost.sh
# 출력 outputs/$JOB_ID/ (기본 local_<시각>), 로그 logs/<JOB_ID>_exp4_cost_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_exp4_cost_out.log") 2> >(tee "logs/${JOB_ID}_exp4_cost_error.log" >&2)

# 인자가 없으면 outputs/ 아래 sessions.csv.gz가 있는 run을 모두 찾아, 아직 quality_<q>/가 없는 것만 처리한다.
# 인자로 run 폴더를 주면 그 run만 처리한다 (이미 있으면 덮어씀). QUALITIES="0.95 0.99" (기본) 로 기준을 바꾼다.
QUALITIES="${QUALITIES:-0.95 0.99}"
if [ $# -gt 0 ]; then runs=("$@"); skip=0
else mapfile -t runs < <(find outputs -name sessions.csv.gz -printf '%h\n' | sort); skip=1; fi
for RUN in "${runs[@]}"; do
  for Q in $QUALITIES; do
    if [ "$skip" = 1 ] && [ -d "$RUN/quality_$Q" ]; then echo "skip $RUN/quality_$Q"; continue; fi
    python -u scripts/exp4_cost.py "$RUN" --quality "$Q"
  done
done
