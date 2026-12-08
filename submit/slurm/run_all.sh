#!/usr/bin/env bash
# E1 → E3 → E4 → E5 → results/ 수합까지 sbatch로 이어서 제출한다. E0 임베딩이 이미 있어야 한다 (setup/download_embeddings.sh 또는 exp0_train).
# 잡은 한 줄로 이어 붙인다 (앞 잡이 성공해야 다음 잡 시작): 같은 노드에서 timing이 겹치지 않는다.
#   1. exp1_geometry   세 카테고리 (E1, E2는 E1 출력으로 계산)     → outputs/<j1>/<Category>/, hardware.txt
#   2. exp3_prefetch   세 카테고리                                   → outputs/<j3>/<Category>/, hardware.txt
#   3. exp4_cost       E3 run, 품질 QUALITIES                        → outputs/<j3>/<Category>/quality_<q>/
#   4. exp5_page_ef    E4가 0.99로 고른 ef를 첫 검색에 쓰고 보충 검색 ef만 낮춤 → outputs/<j5>/<Category>/, hardware.txt
#   5. collect_results E1·E3·E4·E5 → results/rq1~rq5, sources.csv, hardware.md
# 사용: bash submit/slurm/run_all.sh   (repo 루트에서, 인자 없음). Slurm 없이: bash submit/bash/run_all.sh
#       QUALITIES="0.95 0.99" (기본) 로 품질 기준을 바꾼다. E5가 쓰므로 0.99는 빼지 않는다.
set -euo pipefail
export QUALITIES="${QUALITIES:-0.95 0.99}"
CATS=(Video_Games Beauty_and_Personal_Care Books)

j1=$(sbatch --parsable submit/slurm/exp1_geometry.sh)
j3=$(sbatch --parsable --dependency=afterok:"$j1" submit/slurm/exp3_prefetch.sh)
j4=$(sbatch --parsable --dependency=afterok:"$j3" --export=ALL submit/slurm/exp4_cost.sh "${CATS[@]/#/outputs/$j3/}")
j5=$(sbatch --parsable --dependency=afterok:"$j4" submit/slurm/exp5_page_ef.sh "outputs/$j3")
jc=$(sbatch --parsable --dependency=afterok:"$j5" submit/slurm/collect_results.sh "outputs/$j1" "outputs/$j3" "outputs/$j5")
echo "E1 $j1 → E3 $j3 → E4 $j4 (quality $QUALITIES) → E5 $j5 → collect_results $jc"
echo "outputs: outputs/$j1/, outputs/$j3/, outputs/$j5/   results: results/"
