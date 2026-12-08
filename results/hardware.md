# 실험 환경

실험은 Slurm 클러스터 두 곳에서 sbatch로 실행했다.

| 단계 | 클러스터, 노드 | run |
|---|---|---|
| E0 학습 | 연구실 클러스터 n02 | 296386, 296528, 296531 |
| E1 검색 | GSDS 클러스터 b29 | 948187, 948190, 948193 |
| E3 검색 | GSDS 클러스터 b29 | 944853, 944856, 944859 |
| E4 비용 분석 (계산만) | GSDS 클러스터 b23 | 944854~944861 (E3 출력), 948188~948195 (E1 출력) |

**`results/`의 ms 값은 모두 GSDS b29에서 잰 것이다.** E1은 처음에 n02에서 돌렸고 (296387, 296529, 296532),
2026-12-05에 E3와 같은 노드에서 다시 돌려 바꿨다. 품질 값은 n02와 같고 세션 시간은 n02의 1.15 ~ 1.33배다
(`results/rq_log.md` RQ3). n02의 ms 값과 GSDS의 ms 값은 섞어 쓰지 않는다. E0는 timing이 없어 다시 돌리지 않았다.

## GSDS b29 (E1, E3)

| 항목 | 값 |
|---|---|
| CPU | AMD EPYC 7502 32-Core (잡 로그 첫 줄) |
| Slurm 자원 | CPU 8, 메모리 80 GB 요청. GPU 없음 |
| Python | 3.11.18 |
| faiss | faiss-cpu 1.16.0 |
| NumPy / pandas / SciPy | 2.4.6 / 3.1.1 / 1.17.1 |
| matplotlib / tqdm | 3.11.2 / 4.70.1 |
| 코드 | 이 repo의 6d1410c. 실험 코드는 그대로, Slurm 설정(`#SBATCH` 줄)만 GSDS에 맞게 바꿈 |
| 입력 | Release `bpr64_adam_s42`의 임베딩 (n02의 E0가 만든 것) |

- 버전은 `setup/requirements.lock`과 같다. 검색과 분석만 돌려서 이 env에는 torch가 없다.
- 노드를 다른 사용자의 잡과 같이 쓴다. 설정마다 한 번씩, 고정된 순서로 쟀다.
- 같은 노드에서 하루 간격으로 돈 E1과 E3에 공통인 설정 13개의 세션 시간 차이는 `results/rq_log.md` RQ3에 있다.
- 소켓 수, 전체 메모리, OS 버전은 기록하지 않았다.

## n02 (E0)

| 항목 | 값 |
|---|---|
| CPU | AMD EPYC 7543 32-Core × 2 소켓 = 64코어 (코어당 1스레드), x86_64 |
| 메모리 | 515 GB (잡당 80 GB 요청) |
| GPU | NVIDIA RTX A6000 × 8 (학습 잡은 1장 사용) |
| GPU 드라이버 | 550.127.05 (CUDA 12.4) |
| OS | Ubuntu 20.04, Linux 5.15.0-139-generic |

소프트웨어 (conda env `bkms`)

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
| E3 검색 (`scripts/rq3_prefetch.py`) | CPU | CPU 8 |
| 비용 분석 (`scripts/cost_at_quality.py`) | CPU | CPU 2 |

- 검색 timing: 인덱스 빌드만 8스레드, 검색은 `faiss.omp_set_num_threads(1)`로 단일 스레드에서 쿼리 하나씩. `time.perf_counter`로 측정.
- 인덱스: HNSW `M=32`, `efConstruction=200` (IP / L2 변환), exact는 `IndexFlatIP`.
- 평가 사용자: 카테고리마다 2,000명 (seed 0).
