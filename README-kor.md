# RecVectorSearch

BKMS2 (2026 가을) 텀 프로젝트, Team 1. **Multi-Page Recommendation Retrieval.**
프로포절: [docs/proposal.pdf](docs/proposal.pdf) · English: [README.md](README.md)

사용자가 추천 페이지를 넘기며 스크롤하고, 이미 보여준 아이템은 다시 나오면 안 된다.
같은 품질에서 세션 전체 비용이 가장 싼 검색 전략은 무엇인가.

- 페이지당 10개, 최대 20페이지. 세션 동안 user/item vector는 고정
- 매 페이지 제외: 사용자의 학습 상호작용, 이 세션에서 이미 보여준 아이템.
  페이지의 정답은 아직 보여주지 않은 아이템 중 exact top-10
- 전략: ANN 매 페이지 재검색, ANN 한 번 + 캐시, ANN B페이지 prefetch + refill, exact 매 페이지, exact 한 번 + 캐시
- 인덱스: faiss HNSW (M=32, efConstruction=200), inner product vs L2 변환, efSearch sweep. exact는 `IndexFlatIP`
- 모델: BPR matrix factorization, 64차원 + item bias (65차원 벡터)
- 데이터: Amazon 2023 5-core, leave-one-out split. Video_Games (아이템 25.6k), Beauty_and_Personal_Care (207.6k),
  Books (494.9k)

## 폴더 구조

| 경로 | 내용 |
|------|------|
| `scripts/` | 진입점. repo 루트에서 `python scripts/<name>.py`로 실행 |
| `src/recvec/session.py` | 공통 코드: 데이터 로드, 인덱스, 세션 실행, 정답, 지표 |
| `setup/` | 환경 구성, 데이터·임베딩·모델 다운로드, conda env 이름 (`env.sh`), `requirements.lock` |
| `submit/slurm/` | `sbatch`용 잡 스크립트 |
| `submit/bash/` | 같은 잡 스크립트의 일반 셸용. `submit/slurm/`의 파일과 하나씩 대응 |
| `results/` | RQ별·학습 로그, run에서 복사한 요약 표와 그림. RQ별 폴더 |
| `docs/` | 프로포절 |
| `data/`, `outputs/`, `logs/` | 데이터, 실험 원자료, 잡 로그. git 제외 |
| `etc/` | 이전 자료. 지금 파이프라인에서 쓰지 않음 |

## 준비

### 1. 환경

```bash
bash setup/build_env.sh     # conda env `bkms` (Python 3.11) 생성, 이 repo를 editable로 설치
conda activate bkms
```

`build_env.sh`는 CUDA 12.4용 `torch==2.6.0`을 먼저 설치하고, 나머지(`numpy`, `pandas`, `scipy`, `faiss-cpu`, `tqdm`,
`matplotlib`)를 설치한다. 보고한 실험에 쓴 정확한 버전은 `setup/requirements.lock`에 있다.

### 2. 데이터

```bash
bash setup/download_data.sh                  # 세 카테고리 전부
bash setup/download_data.sh Video_Games      # 일부만
```

`data/5core/<Category>.{train,valid,test}.jsonl`에 저장된다
(Hugging Face `yufan/amazon2023-user-interactions`, `last_out/`).
이미 있는 파일은 건너뛰고, 중간에 끊긴 파일은 이어 받는다.

### 3. 학습된 모델 (선택, E0를 건너뜀)

학습은 RTX A6000 한 장에서 약 3시간 걸린다 (Books만 2시간 23분). 학습된 모델은 GitHub Release `bpr64_adam_s42`에 있다.

```bash
bash setup/download_embeddings.sh            # data/embeddings/<Category>_bpr64_adam_s42_{U,V}.npy, E1과 E3가 읽는다
bash setup/download_weights.sh               # data/weights/<Category>_bpr64_adam_s42.pt, BPR 체크포인트
```

둘 다 `download_data.sh`처럼 카테고리 이름을 받는다. 임베딩을 받았으면 E1부터 시작하면 된다.
체크포인트 파일은 각 E0 run의 `checkpoints/bpr.pt`와 같다: `{state_dict, lr, reg, epochs}`.

## 내 환경에 맞추기

**Conda env.** 모든 잡 스크립트가 읽는 `setup/env.sh`에 env 이름을 채운다.

```bash
CONDA_ENV="${CONDA_ENV:-bkms}"     # setup/build_env.sh가 만든 env
```

스크립트는 `conda info --base`로 conda 위치를 찾으므로 `conda`가 `PATH`에 있어야 한다 (`conda init` 후에는 있다).
env는 실행할 때 줘도 된다: `CONDA_ENV=bkms bash submit/bash/exp0_train.sh Video_Games`.
repo에는 `CONDA_ENV`가 비어 있어서, 채우기 전에는 잡이 안내 메시지를 내고 멈춘다.

**Slurm.** `submit/slurm/`의 스크립트는 `#SBATCH` 줄이 우리 클러스터 기준이다. 아래 줄을 각자 환경에 맞게 바꾼다.

| 줄 | 우리 값 | 비고 |
|----|---------|------|
| `--partition` | `gpu` | |
| `--nodelist` | `n02` | timing 실험은 모두 노드 하나에서 돌렸다. 줄을 지우거나 자기 노드로 바꾼다 |
| `--gres=gpu:1` | 학습만 | 검색과 분석 잡은 CPU만 쓴다 |
| `--cpus-per-task` | 2 (학습, 분석), 8 (검색) | 검색 잡은 인덱스 빌드만 8스레드, 검색은 1스레드 |

로그는 `logs/<jobid>_<jobname>_{out,error}.log`, 출력은 `outputs/<jobid>/<Category>/`.

**CUDA.** GPU는 학습에만 쓴다. 우리 노드는 드라이버 550 (CUDA 12.4)이라 `build_env.sh`가 torch cu124 빌드를 설치한다.
드라이버가 다르면 `setup/build_env.sh`의 torch 줄을 바꾼다 (https://pytorch.org/get-started/locally/ 참고).

**Slurm 없이.** `submit/slurm/` 대신 `submit/bash/`를 쓴다. `submit/bash/`의 각 파일은 `submit/slurm/`의 같은 이름 파일과 인자, 실행 명령이 같고,
지금 셸에서 돈다. 출력은 `outputs/local_<시각>/` (`JOB_ID`를 주면 `outputs/$JOB_ID/`), 로그는 `logs/`와 터미널에 나온다.
Python 스크립트를 직접 불러도 된다 (아래 "실행").

**torch와 faiss.** 한 프로세스에서 같이 import하지 않는다 (macOS에서 segfault나 멈춤).
학습은 torch만, 검색은 faiss만, 분석은 pandas만 쓴다.

## 실행

repo 루트에서 실행한다. 순서:

| 단계 | 하는 일 | 잡 스크립트 | Python 스크립트 |
|------|---------|-------------|-----------------|
| E0 | BPR 학습: valid로 lr × reg 튜닝, train+valid 재학습, test HR@10, 임베딩 저장 | `exp0_train.sh` | `exp0_train.py` |
| E1 | RQ1/RQ2: inner product vs L2 변환 HNSW × efSearch, B=1과 B=20, + exact | `exp1_geometry.sh` | `exp1_geometry.py` |
| E2 | RQ1: 페이지 깊이별 품질. 따로 돌리지 않고 E1 출력으로 계산 | — | — |
| E3 | RQ3: prefetch 크기 B ∈ {1,2,4,5,10,20} × efSearch, L2 변환 HNSW + exact | `exp3_prefetch.sh` | `exp3_prefetch.py` |
| E4 | RQ3/RQ4: 전략마다 품질 기준을 넘는 최소 efSearch, 누적 비용, crossover 페이지, 기대 비용 | `exp4_cost.sh` | `exp4_cost.py` |
| E5 | 첫 검색은 정확하게 (L2: E4가 품질 0.99로 고른 ef, IP: 1024), 보충 검색만 efSearch를 낮춤. 바꾸지 않은 설정과 HR, 점수 비율, 비용 비교 | `exp5_page_ef.sh` | `exp5_page_ef.py` |
| — | E1, E3, E4 결과를 RQ별로 `results/`에 모으고, 노드 사양을 `results/hardware.md`에 기록 | `collect_results.sh` | `collect_results.py` |

임베딩이 준비돼 있으면 (E0 또는 `setup/download_embeddings.sh`) E1 → E3 → E4 → E5 → `results/` 수합을 한 번에 돌릴 수 있다.

```bash
bash submit/slurm/run_all.sh    # 잡 4개를 제출. 앞 잡이 성공해야 다음 잡이 시작한다
bash submit/bash/run_all.sh     # Slurm 없이: 지금 셸에서 차례대로 실행
```

이때 E4는 이번 E3 run만 분석하고, E5는 그 E4 결과에서 ef를 읽는다. `collect_results`는 이번 run들로
`results/rq1_page_depth/`~`rq5_page_ef/`, `sources.csv`, `hardware.md`의 자동 생성 부분을 새로 만든다. E0, E1, E3, E5 run은 실행한 노드 사양과 라이브러리 버전을
`outputs/<jobid>/hardware.txt`에 남긴다 (`setup/record_hardware.sh`).

단계별로 돌리려면 잡 스크립트를 순서대로, 앞 잡이 끝난 뒤에 실행한다. 인자는 필요 없다.

```bash
sbatch submit/slurm/exp0_train.sh       # 또는 bash submit/bash/exp0_train.sh   (모델을 받았으면 건너뜀)
sbatch submit/slurm/exp1_geometry.sh
sbatch submit/slurm/exp3_prefetch.sh
sbatch submit/slurm/exp4_cost.sh
sbatch submit/slurm/exp5_page_ef.sh outputs/<E3 jobid>
sbatch submit/slurm/collect_results.sh outputs/<E1 jobid> outputs/<E3 jobid> outputs/<E5 jobid>
```

- E0, E1, E3는 잡 하나에서 세 카테고리를 차례대로 돌고, `outputs/<jobid>/<Category>/`에 저장한다.
  일부만 돌리려면 카테고리 이름을 준다: `sbatch submit/slurm/exp1_geometry.sh Books`.
- E4는 `outputs/` 아래에서 `sessions.csv.gz`가 있고 `quality_<q>/`가 아직 없는 run을 모두 찾아 품질 0.95, 0.99로 분석한다
  (`QUALITIES="0.95 0.99"`). run 폴더를 주면 그것만 분석한다: `sbatch submit/slurm/exp4_cost.sh outputs/<jobid>/Books`.
  E4는 E1과 E3가 끝난 뒤에 시작한다.
- timing 노드에서는 잡을 하나씩 돌린다. 검색끼리 CPU를 나눠 쓰지 않게 하려는 것이다.
- Python 스크립트는 카테고리 하나를 받는다: `python scripts/exp1_geometry.py Books --out outputs/<name>`.

E0는 GPU가 필요하다. E1과 E3는 E0가 저장한 `data/embeddings/<Category>_bpr64_adam_s42_{U,V}.npy`를 읽는다.
품질은 20페이지 후 exact 순위와의 누적 overlap@200 평균이다.

우리 노드(AMD EPYC 7543, RTX A6000)에서 걸린 시간:

| 단계 | Video_Games | Beauty | Books |
|------|-------------|--------|-------|
| E0 | 3분 | 51분 | 2시간 23분 |
| E1 | 3분 | 6분 | 10분 |
| E4 | 1분 미만 | 1분 미만 | 1분 미만 |

E1, E3, E4는 GSDS 클러스터 노드 하나(AMD EPYC 7502)에서도 돌렸고, `results/`의 E1, E3, E4 수치는 그 run의 것이다
(`results/hardware.md`). 거기서 걸린 시간:

| 단계 | Video_Games | Beauty | Books |
|------|-------------|--------|-------|
| E1 | 4분 | 8분 | 14분 |
| E3 | 13분 | 19분 | 32분 |
| E4 | 1분 미만 | 1분 미만 | 1분 미만 |

**Legacy.** `scripts/pilot_check.py`, `scripts/pilot_pagination.py`는 프로포절 때의 파일럿이다.
위 파이프라인에 포함되지 않고, 임베딩을 다른 이름으로 저장한다.

## 결과 보기

run마다 `outputs/<jobid>/<Category>/`에 저장된다 (이름 변경 전 run은 `outputs/<jobid>/`).

| 파일 | 내용 |
|------|------|
| `config.yml` | run 설정. 첫 줄이 실험 설명 |
| `results.csv`, `curve.csv`, `train_curve.png` | E0: lr × reg별 valid/test HR@10, epoch별 loss와 HR, 그 그림 |
| `checkpoints/bpr.pt` | E0: 학습한 weight |
| `summary.csv` | E1/E3: (geometry, B, efSearch)마다 한 행. overlap, 점수 비율, HR, 세션 시간, ndis, 미달 페이지 (E3는 첫 페이지 시간, 세션 메모리 추가) |
| `sessions.csv.gz` | E1/E3: (설정, 사용자, 페이지)마다 한 행. 원자료 |
| `*.png` | E1/E3: 페이지별 overlap, efSearch별 품질, 품질 vs 세션 시간 |
| `quality_<q>/` | cost: `picked.csv` (고른 설정), `cum_cost.csv`, `crossover.csv`, `expected_cost.csv`, `matched.csv`, `cum_cost.png` |

`results/`에는 보고서에 쓰는 것만 둔다.

- `results/rq_log.md`: RQ별 가설, 평가, 상태와 수치, 근거 run
- `results/model/`: E0 표와 `train_log.md` (학습 run, 고른 하이퍼파라미터, HR)
- `results/rq1_page_depth/`, `results/rq2_geometry/`: E1 표와 그림
- `results/rq3_crossover/`: E3·E4 표 (고른 설정, crossover, 누적 비용, 품질 맞춘 쌍)와 그림
- `results/rq4_strategy/`: p별 기대 비용, `best_strategy.csv` (카테고리 × 품질 × p마다 최저와 차순위)
- `results/rq5_page_ef/`: E5 표 (설정별 HR, 점수 비율, 기준 대비 차이와 신뢰구간, 절감률; B별로 고른 설정; 기대 비용)와 그림
- `results/sources.csv`: 각 폴더의 원본 run과 노드
  표에는 `category` 열 (E4는 `quality_target`도)이 있고, 그림 이름 끝에 카테고리가 붙는다.
- `results/hardware.md`: 하드웨어와 라이브러리 버전. `collect_results` 표시 사이는 자동 생성, 나머지는 직접 작성
