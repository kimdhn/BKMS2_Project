#!/usr/bin/env bash
# E0가 만든 BPR 임베딩을 GitHub Release에서 data/embeddings/에 받는다. 받으면 학습 없이 E1/E3를 돌릴 수 있다.
# 사용: bash setup/download_embeddings.sh [Category ...]   (repo 루트에서, 기본: 세 카테고리 전부)
# 이미 받은 파일은 건너뛰고, 중간에 끊긴 파일은 이어 받는다.
set -euo pipefail
TAG=bpr64_adam_s42      # Release 태그 = 임베딩 이름의 태그 (scripts/exp0_train.py의 TAG)
BASE=https://github.com/kimdhn/BKMS2_Project/releases/download/$TAG
OUT=data/embeddings
mkdir -p "$OUT"

cats=("$@")
[ ${#cats[@]} -gt 0 ] || cats=(Video_Games Beauty_and_Personal_Care Books)

for c in "${cats[@]}"; do
  for s in U V; do
    name="${c}_${TAG}_$s.npy"; f="$OUT/$name"
    if [ -f "$f" ] && [ ! -f "$f.part" ]; then echo "skip $f"; continue; fi
    echo "get  $f"
    curl -fL --retry 3 -C - -o "$f.part" "$BASE/$name"
    mv "$f.part" "$f"
  done
done
