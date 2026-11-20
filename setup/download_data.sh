#!/usr/bin/env bash
# Amazon 2023 5-core leave-one-out split을 data/5core/에 받는다 (HF yufan/amazon2023-user-interactions, last_out/).
# 사용: bash setup/download_data.sh [Category ...]   (repo 루트에서, 기본: 세 카테고리 전부)
# 이미 받은 파일은 건너뛰고, 중간에 끊긴 파일은 이어 받는다.
set -euo pipefail
BASE=https://huggingface.co/datasets/yufan/amazon2023-user-interactions/resolve/main/last_out
OUT=data/5core
mkdir -p "$OUT"

cats=("$@")
[ ${#cats[@]} -gt 0 ] || cats=(Video_Games Beauty_and_Personal_Care Books)

for c in "${cats[@]}"; do
  for s in train valid test; do
    f="$OUT/$c.$s.jsonl"
    if [ -f "$f" ] && [ ! -f "$f.part" ]; then echo "skip $f"; continue; fi
    echo "get  $f"
    curl -fL --retry 3 -C - -o "$f.part" "$BASE/$c.$s.jsonl"
    mv "$f.part" "$f"
  done
done
