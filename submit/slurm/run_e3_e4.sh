#!/usr/bin/env bash
# 카테고리마다 E3 (e3_prefetch) → E4 (e4_cost) (QUALITIES 각각) 를 sbatch로 제출한다. E0 임베딩이 이미 있어야 한다.
# 모든 잡을 한 줄로 이어 붙인다 (앞 잡이 성공해야 다음 잡 시작): timing이 겹치지 않고 CPU 한도도 넘지 않는다.
# 사용: bash submit/slurm/run_e3_e4.sh [Category ...]   (repo 루트에서, 기본 3개 카테고리). Slurm 없이: bash submit/bash/run_e3_e4.sh
#       QUALITIES="0.95 0.99" (기본) 로 품질 기준을 바꾼다.
set -euo pipefail
QUALITIES="${QUALITIES:-0.95 0.99}"
[ $# -gt 0 ] || set -- Video_Games Beauty_and_Personal_Care Books

dep=()
for CATEGORY in "$@"; do
  j_e3=$(sbatch --parsable "${dep[@]}" submit/slurm/e3_prefetch.sh "$CATEGORY")
  last=$j_e3
  for Q in $QUALITIES; do
    last=$(sbatch --parsable --dependency=afterok:"$last" submit/slurm/e4_cost.sh "outputs/$j_e3" "$Q")
    echo "$CATEGORY: E3 $j_e3 → E4 $last (quality $Q)"
  done
  dep=(--dependency=afterok:"$last")
done
