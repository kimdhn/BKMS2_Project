# 실험 환경

모든 실험(E0 학습, E1 검색, 비용 분석)은 Slurm 노드 n02 한 대에서 sbatch로 실행했다.

## 하드웨어 (n02)

| 항목 | 값 |
|---|---|
| CPU | AMD EPYC 7543 32-Core × 2 소켓 = 64코어 (코어당 1스레드), x86_64 |
| 메모리 | 515 GB (잡당 80 GB 요청) |
| GPU | NVIDIA RTX A6000 × 8 (학습 잡은 1장 사용) |
| GPU 드라이버 | 550.127.05 (CUDA 12.4) |
| OS | Ubuntu 20.04, Linux 5.15.0-139-generic |

## 소프트웨어 (conda env `bkms`)

| 항목 | 버전 |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.6.0+cu124 (CUDA runtime 12.4.127) |
| faiss | faiss-cpu 1.16.0 (AVX2 빌드, EPYC 7543은 AVX512 미지원) |
| NumPy / pandas / SciPy | 2.4.6 / 3.1.1 / 1.17.1 |
| matplotlib / tqdm | 3.11.2 / 4.70.1 |

전체 목록은 `setup/requirements.lock`.

## 실행 조건

| 단계 | 장치 | Slurm 자원 |
|---|---|---|
| E0 BPR 학습 (`scripts/train_bpr.py`) | GPU 1장 | CPU 2 |
| E1 검색 (`scripts/rq2_geometry.py`) | CPU | CPU 8 |
| 비용 분석 (`scripts/cost_at_quality.py`) | CPU | CPU 2 |

- 검색 timing: 인덱스 빌드만 8스레드, 검색은 `faiss.omp_set_num_threads(1)`로 단일 스레드에서 쿼리 하나씩. `time.perf_counter`로 측정.
- 인덱스: HNSW `M=32`, `efConstruction=200` (IP / L2 변환), exact는 `IndexFlatIP`.
- 평가 사용자: 카테고리마다 2,000명 (seed 0).
