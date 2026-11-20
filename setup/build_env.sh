#!/usr/bin/env bash
# conda env `bkms`를 만들고 이 repo를 editable로 설치한 뒤, 설치 버전을 lock 파일에 기록한다.
# 사용: bash setup/build_env.sh   (repo 루트에서)
set -euo pipefail
conda create -y -n bkms python=3.11
conda run --live-stream -n bkms pip install -e ".[dev]" matplotlib ipykernel
conda run --live-stream -n bkms pip freeze > setup/requirements.lock
