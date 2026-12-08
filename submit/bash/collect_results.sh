#!/usr/bin/env bash
# E1, E3, E4 (와 E5) 출력을 results/에 RQ별로 모으고, run이 기록한 노드 사양을 results/hardware.md에 적는다 (pandas만)
# 사용: bash submit/bash/collect_results.sh outputs/<E1 run> outputs/<E3 run> [outputs/<E5 run>]   (repo 루트에서). sbatch 버전: submit/slurm/collect_results.sh
# 로그 logs/<JOB_ID>_collect_results_{out,error}.log (터미널에도 출력)
set -euo pipefail
JOB_ID="${JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
cd "$(dirname "$0")/../.."
source setup/env.sh
exec > >(tee "logs/${JOB_ID}_collect_results_out.log") 2> >(tee "logs/${JOB_ID}_collect_results_error.log" >&2)

E1="${1:?usage: <script> outputs/<E1 run> outputs/<E3 run>}"
E3="${2:?usage: <script> outputs/<E1 run> outputs/<E3 run>}"
E5="${3:-}"
python -u scripts/collect_results.py --e1 "$E1" --e3 "$E3" ${E5:+--e5 "$E5"}
