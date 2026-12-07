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
| `results/` | RQ별 가설·평가 로그, run에서 복사한 요약 표와 그림 |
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
env는 실행할 때 줘도 된다: `CONDA_ENV=bkms bash submit/bash/e0_train.sh Video_Games`.
repo에는 `CONDA_ENV`가 비어 있어서, 채우기 전에는 잡이 안내 메시지를 내고 멈춘다.

**Slurm.** `submit/slurm/`의 스크립트는 `#SBATCH` 줄이 우리 클러스터 기준이다. 아래 줄을 각자 환경에 맞게 바꾼다.

| 줄 | 우리 값 | 비고 |
|----|---------|------|
| `--partition` | `gpu` | |
| `--nodelist` | `n02` | timing 실험은 모두 노드 하나에서 돌렸다. 줄을 지우거나 자기 노드로 바꾼다 |
| `--gres=gpu:1` | 학습만 | 검색과 분석 잡은 CPU만 쓴다 |
| `--cpus-per-task` | 2 (학습, 분석), 8 (검색) | 검색 잡은 인덱스 빌드만 8스레드, 검색은 1스레드 |

로그는 `logs/<jobid>_<jobname>_{out,error}.log`, 출력은 `outputs/<jobid>/`.

**CUDA.** GPU는 학습에만 쓴다. 우리 노드는 드라이버 550 (CUDA 12.4)이라 `build_env.sh`가 torch cu124 빌드를 설치한다.
드라이버가 다르면 `setup/build_env.sh`의 torch 줄을 바꾼다 (https://pytorch.org/get-started/locally/ 참고).

**Slurm 없이.** `submit/slurm/` 대신 `submit/bash/`를 쓴다. `submit/bash/`의 각 파일은 `submit/slurm/`의 같은 이름 파일과 인자, 실행 명령이 같고,
지금 셸에서 돈다. 출력은 `outputs/local_<시각>/` (`JOB_ID`를 주면 `outputs/$JOB_ID/`), 로그는 `logs/`와 터미널에 나온다.
Python 스크립트를 직접 불러도 된다 (아래 "실행").

**torch와 faiss.** 한 프로세스에서 같이 import하지 않는다 (macOS에서 segfault나 멈춤).
학습은 torch만, 검색은 faiss만, 분석은 pandas만 쓴다.

## 실행

repo 루트에서 실행한다. 순서:

| 단계 | 하는 일 | 잡 스크립트 | 인자 |
|------|---------|-------------|------|
| E0 | BPR 학습: valid로 lr × reg 튜닝, train+valid 재학습, test HR@10, 임베딩 저장 | `e0_train.sh` | `<Category>` |
| E1 | RQ1/RQ2: inner product vs L2 변환 HNSW × efSearch, B=1과 B=20, + exact | `e1_geometry.sh` | `<Category>` |
| E3 | RQ3: prefetch 크기 B ∈ {1,2,4,5,10,20} × efSearch, L2 변환 HNSW + exact | `e3_prefetch.sh` | `<Category>` |
| E4 | RQ3/RQ4: 전략마다 품질 기준을 넘는 최소 efSearch, 누적 비용, crossover 페이지, 기대 비용 | `e4_cost.sh` | `outputs/<E1 또는 E3 run> <quality>` |

```bash
sbatch submit/slurm/e0_train.sh Video_Games        # Slurm
bash submit/bash/e0_train.sh Video_Games           # Slurm 없이
python scripts/train_bpr.py Video_Games      # Python 직접 (cost는 --quality <q>)
```

E0는 GPU가 필요하다. E1과 E3는 E0가 저장한 `data/embeddings/<Category>_bpr64_adam_s42_{U,V}.npy`를 읽는다.
품질은 20페이지 후 exact 순위와의 누적 overlap@200 평균이다.

`run_e3_e4.sh`는 카테고리마다 E3와 품질 기준별 E4를 차례로 실행한다
(기본: 세 카테고리, `QUALITIES="0.95 0.99"`). E0 임베딩이 있어야 한다.

```bash
bash submit/slurm/run_e3_e4.sh [Category ...] # 잡을 이어서 제출. 앞 잡이 성공해야 다음 잡 시작
bash submit/bash/run_e3_e4.sh [Category ...]  # 같은 단계를 지금 셸에서 차례대로 실행
```

이어 붙이는 이유는 노드 하나에서 timing 실험이 겹치지 않게 하려는 것이다. Slurm 잡이 실패하면 그 뒤 잡은 대기 상태로 남는다
(`DependencyNeverSatisfied`). `scancel`로 지운다.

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

run마다 `outputs/<jobid>/`에 저장된다.

| 파일 | 내용 |
|------|------|
| `config.yml` | run 설정. 첫 줄이 실험 설명 |
| `results.csv`, `curve.csv` | E0: lr × reg별 valid/test HR@10, epoch별 loss와 HR |
| `checkpoints/bpr.pt` | E0: 학습한 weight |
| `summary.csv` | E1/E3: (geometry, B, efSearch)마다 한 행. overlap, 점수 비율, HR, 세션 시간, ndis, 미달 페이지 (E3는 첫 페이지 시간, 세션 메모리 추가) |
| `sessions.csv.gz` | E1/E3: (설정, 사용자, 페이지)마다 한 행. 원자료 |
| `*.png` | E1/E3: 페이지별 overlap, efSearch별 품질, 품질 vs 세션 시간 |
| `quality_<q>/` | cost: `picked.csv` (고른 설정), `cum_cost.csv`, `crossover.csv`, `expected_cost.csv`, `matched.csv`, `cum_cost.png` |

`results/`에는 보고서에 쓰는 것만 둔다.

- `results/rq_log.md`: RQ별 가설, 평가, 상태와 수치, 근거 run
- `results/<category>/`: E0/E1/E3 요약 표, 그림, 비용 표 사본. `quality_<q>/`는 E1 출력, `e3_quality_<q>/`는 E3 출력의 비용 표. `sources.txt`에 원본 run
- `results/hardware.md`: 하드웨어와 라이브러리 버전
