#!/usr/bin/env bash
# 카테고리마다 E3 (e3_prefetch) → E4 (e4_cost) (QUALITIES 각각) 를 지금 셸에서 차례대로 실행한다. E0 임베딩이 이미 있어야 한다.
# 하나가 실패하면 거기서 멈춘다. 출력 outputs/local_<시각>_e3/, 로그 logs/.
# 사용: bash submit/bash/run_e3_e4.sh [Category ...]   (repo 루트에서, 기본 3개 카테고리). sbatch 버전: submit/slurm/run_e3_e4.sh
#       QUALITIES="0.95 0.99" (기본) 로 품질 기준을 바꾼다.
set -euo pipefail
QUALITIES="${QUALITIES:-0.95 0.99}"
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books
cd "$(dirname "$0")/../.."

for CATEGORY in "$@"; do
  t=local_$(date +%Y%m%d_%H%M%S)
  JOB_ID="${t}_e3" bash submit/bash/e3_prefetch.sh "$CATEGORY"
  for Q in $QUALITIES; do
    JOB_ID="${t}_e4_$Q" bash submit/bash/e4_cost.sh "outputs/${t}_e3" "$Q"
  done
  echo "$CATEGORY: E3 outputs/${t}_e3 → quality_{${QUALITIES// /,}}/"
done
