#!/usr/bin/env bash
# E0에서 학습한 BPR weight(체크포인트)를 GitHub Release에서 data/weights/에 받는다.
# 파일 하나가 outputs/<E0 jobid>/checkpoints/bpr.pt와 같다: {state_dict, lr, reg, epochs}.
# 사용: bash setup/download_weights.sh [Category ...]   (repo 루트에서, 기본: 세 카테고리 전부)
# 이미 받은 파일은 건너뛰고, 중간에 끊긴 파일은 이어 받는다.
set -euo pipefail
TAG=bpr64_adam_s42      # Release 태그 = 임베딩 이름의 태그 (scripts/exp0_train.py의 TAG)
BASE=https://github.com/kimdhn/BKMS2_Project/releases/download/$TAG
OUT=data/weights
mkdir -p "$OUT"

cats=("$@")
[ ${#cats[@]} -gt 0 ] || cats=(Video_Games Beauty_and_Personal_Care Books)

for c in "${cats[@]}"; do
  name="${c}_${TAG}.pt"; f="$OUT/$name"
  if [ -f "$f" ] && [ ! -f "$f.part" ]; then echo "skip $f"; continue; fi
  echo "get  $f"
  curl -fL --retry 3 -C - -o "$f.part" "$BASE/$name"
  mv "$f.part" "$f"
done
