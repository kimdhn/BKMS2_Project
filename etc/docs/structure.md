# 폴더 구성

## 구조

```
BKMS 2/                      # 강의 폴더: Slides, 과제, 튜토리얼 노트북 (프로젝트 밖)
└── RecVectorSearch/         # 텀 프로젝트 (이 repo)
    ├── CLAUDE.md            # 에이전트용 요약 규칙
    ├── README.md
    ├── pyproject.toml       # 패키지 recvec (src/), `pip install -e .`
    ├── src/recvec/          # 라이브러리 코드 (지금은 비어 있음, 파일럿 로직을 옮겨 올 곳)
    ├── scripts/             # 실행 진입점. 지금은 파일럿 스크립트
    ├── configs/             # 실행 설정 (YAML). 본 실험부터 사용
    ├── setup/               # build_env.sh, requirements.lock
    ├── tests/               # 빠르게 도는 테스트
    ├── docs/                # 문서 (한국어). proposals/: 제안서와 선택 근거
    ├── data/                # 데이터와 임베딩 (git 제외)
    ├── outputs/<run>/       # 결과물 (git 제외)
    ├── logs/                # 실행 로그 (git 제외)
    └── scratch/<user>/      # 개인 작업 공간: 노트북, 임시 스크립트 (git 제외)
```

## 데이터

| 경로 | 내용 | 출처 |
|------|------|------|
| `data/5core/<Category>.{train,valid,test}.jsonl` | Amazon 2023 공식 5-core leave-one-out split (Video_Games, Beauty_and_Personal_Care, Books) | HF `yufan/amazon2023-user-interactions`, `last_out/` |
| `data/kcore/<name>.{train,valid,test}.jsonl` | 원본 리뷰로 직접 만든 k-core split (튜토리얼 방식: 사용자별 마지막 리뷰 = test, valid 없음) | `scripts/make_kcore.py` |
| `data/raw/amazon2023/` | 원본 리뷰. `All_Beauty`(튜토리얼 데이터), `Video_Games.jsonl.gz`(**다운로드 미완료, 이어받기 필요**) | McAuley Lab `raw/review_categories/` |
| `data/raw/retailrocket/events.csv` | Retailrocket 이벤트 (proposal C 검토용) | Kaggle |
| `data/embeddings/<data>_bpr64_s<seed>_e<epochs>_{U,V}.npy` | BPR 임베딩 (65차원 = 64 + bias). U는 user, V는 item | `scripts/pilot_check.py` |

Video_Games 원본 이어받기:
```
curl -L -C - -o data/raw/amazon2023/Video_Games.jsonl.gz \
  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz
```

## 환경

| 항목 | 값 |
|------|----|
| conda env | `bkms` (Python 3.11). 만들기: `bash setup/build_env.sh` |
| 버전 | `setup/requirements.lock` (faiss-cpu 1.15.1, torch 2.15, numpy 2.4) |
| 하드웨어 | Apple M1 Pro 8코어, 16 GB (timing은 이 기계 기준) |

**macOS 주의:** pip로 설치한 torch와 faiss는 각자 OpenMP 런타임을 가져와서, 한 프로세스에서 같이 쓰면
segfault(faiss 먼저) 또는 멈춤(torch 먼저)이 난다. 학습과 검색은 다른 프로세스에서 돌린다.
`pilot_check.py`는 학습 후 임베딩을 저장하고 자기 자신을 다시 실행해 faiss만 쓰는 방식으로 피한다.

## 어디에 두나

| 무엇 | 위치 |
|------|------|
| 새 실행 진입점 | `scripts/<what_it_does>.py` (로직이 커지면 `src/recvec/`로 옮기고 스크립트는 얇게) |
| 새 데이터 split | `data/<kind>/`, 만드는 스크립트는 `scripts/` |
| 임베딩 | `data/embeddings/` |
| 실험 결과 | `outputs/<run>/` |
| 제안서, 결정 문서 | `docs/proposals/` |
| 개인 노트북 | `scratch/<user>/` |
