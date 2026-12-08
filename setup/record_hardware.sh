#!/usr/bin/env bash
# 잡이 돈 노드의 사양과 라이브러리 버전을 <out_dir>/hardware.txt에 "key: value"로 적는다. 잡 스크립트가 부른다.
# 사용: bash setup/record_hardware.sh <out_dir>
# 라이브러리는 import하지 않고 설치 버전만 읽는다 (torch와 faiss를 한 프로세스에 올리지 않기 위해).
set -euo pipefail
out="${1:?usage: bash setup/record_hardware.sh <out_dir>}"
mkdir -p "$out"
cpu() { lscpu | sed -n "s/^$1:[[:space:]]*//p" | head -1; }
{
  echo "host: $(hostname)"
  echo "cpu: $(cpu 'Model name')"
  echo "sockets: $(cpu 'Socket(s)')"
  echo "cores_per_socket: $(cpu 'Core(s) per socket')"
  echo "threads_per_core: $(cpu 'Thread(s) per core')"
  echo "memory_total: $(awk '/MemTotal/ {printf "%.0f GB", $2 / 1048576}' /proc/meminfo)"
  echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
  echo "kernel: $(uname -r)"
  echo "slurm_job: ${SLURM_JOB_ID:-none}"
  echo "slurm_cpus_per_task: ${SLURM_CPUS_PER_TASK:-none}"
  echo "slurm_mem_mb: ${SLURM_MEM_PER_NODE:-none}"
  if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
  else
    echo "gpu: none"
  fi
  python - <<'PY'
import platform
from importlib.metadata import version, PackageNotFoundError
print(f"python: {platform.python_version()}")
for name in ["torch", "faiss-cpu", "numpy", "pandas", "scipy", "matplotlib"]:
    try:
        v = version(name)
    except PackageNotFoundError:
        v = "not installed"
    print(f"{name}: {v}")
PY
} > "$out/hardware.txt"
