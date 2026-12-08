#!/usr/bin/env bash
# E1 → E3 → E4 → E5 → results/ 수합까지 지금 셸에서 차례대로 실행한다. E0 임베딩이 이미 있어야 한다 (setup/download_embeddings.sh 또는 exp0_train).
# 하나가 실패하면 거기서 멈춘다.
#   1. exp1_geometry   세 카테고리 (E1, E2는 E1 출력으로 계산)     → outputs/local_<시각>_e1/<Category>/, hardware.txt
#   2. exp3_prefetch   세 카테고리                                   → outputs/local_<시각>_e3/<Category>/, hardware.txt
#   3. exp4_cost       E3 run, 품질 QUALITIES                        → outputs/local_<시각>_e3/<Category>/quality_<q>/
#   4. exp5_page_ef    E4가 0.99로 고른 ef를 첫 검색에 쓰고 보충 검색 ef만 낮춤 → outputs/local_<시각>_e5/<Category>/, hardware.txt
#   5. collect_results E1·E3·E4·E5 → results/rq1~rq5, sources.csv, hardware.md
# 사용: bash submit/bash/run_all.sh   (repo 루트에서, 인자 없음). sbatch 버전: submit/slurm/run_all.sh
#       QUALITIES="0.95 0.99" (기본) 로 품질 기준을 바꾼다. E5가 쓰므로 0.99는 빼지 않는다.
set -euo pipefail
export QUALITIES="${QUALITIES:-0.95 0.99}"
CATS=(Video_Games Beauty_and_Personal_Care Books)
cd "$(dirname "$0")/../.."

t=local_$(date +%Y%m%d_%H%M%S)
JOB_ID="${t}_e1" bash submit/bash/exp1_geometry.sh
JOB_ID="${t}_e3" bash submit/bash/exp3_prefetch.sh
JOB_ID="${t}_e4" bash submit/bash/exp4_cost.sh "${CATS[@]/#/outputs/${t}_e3/}"
JOB_ID="${t}_e5" bash submit/bash/exp5_page_ef.sh "outputs/${t}_e3"
JOB_ID="${t}_collect" bash submit/bash/collect_results.sh "outputs/${t}_e1" "outputs/${t}_e3" "outputs/${t}_e5"
echo "done. outputs: outputs/${t}_e1/, outputs/${t}_e3/, outputs/${t}_e5/   results: results/"
