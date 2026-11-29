#!/usr/bin/env bash
# conda env `bkms`를 만들고 이 repo를 editable로 설치한 뒤, 설치 버전을 lock 파일에 기록한다.
# 사용: bash setup/build_env.sh   (repo 루트에서)
set -euo pipefail
conda create -y -n bkms python=3.11
# n01/n02 드라이버가 CUDA 12.4까지라 torch를 cu124 빌드로 먼저 설치 (cu124 최신이 2.6.0)
conda run --live-stream -n bkms pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
conda run --live-stream -n bkms pip install -e ".[dev]" matplotlib ipykernel
conda run --live-stream -n bkms pip freeze > setup/requirements.lock
