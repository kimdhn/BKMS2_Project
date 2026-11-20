# RecVectorSearch

BKMS2 (2026 가을) 텀 프로젝트, Team 1. **Multi-Page Recommendation Retrieval.**
최종 프로포절: [docs/proposal.pdf](docs/proposal.pdf)

사용자가 페이지를 넘기며 스크롤하고 이미 보여준 아이템은 다시 나오지 않을 때,
같은 품질에서 가장 싼 검색 전략은 무엇인가. (계산량 vs 세션 상태)

- 페이지당 10개, 최대 20페이지. 세션 동안 user/item vector 고정
- 학습 상호작용과 이미 보여준 아이템을 제외. 정답은 아직 보여주지 않은 아이템 중 exact top-10
- 전략: ANN 매 페이지 재검색 / ANN 한 번 + 캐시 / ANN prefetch + refill / exact 매 페이지 / exact 한 번 + 캐시
- 인덱스: HNSW (M=32, efConstruction=200), inner product vs L2 변환. efSearch sweep
- 데이터: Amazon 2023 5-core. Video_Games (작은 카탈로그), Beauty_and_Personal_Care (메인), Books (큰 카탈로그)

## 시작

```bash
bash setup/build_env.sh          # conda env `bkms`
conda activate bkms
```

## 스크립트 (repo 루트에서 실행)

| 스크립트 | 하는 일 |
|----------|---------|
| `scripts/pilot_check.py <data>` | BPR 학습·임베딩 저장, HR@10, HNSW vs exact |
| `scripts/pilot_pagination.py <data>` | 연속 추천 파일럿: 캐시 vs 페이지별 재검색 |
| `scripts/rq2_geometry.py [data] [--users N]` | RQ2: inner product vs L2 HNSW, efSearch sweep, 20페이지 |

## 데이터 (git 제외)

| 경로 | 내용 |
|------|------|
| `data/5core/<Category>.{train,valid,test}.jsonl` | Amazon 2023 5-core leave-one-out split (HF `yufan/amazon2023-user-interactions`, `last_out/`) |
| `data/embeddings/<data>_bpr64_s42_e20_{U,V}.npy` | BPR 임베딩 (64 + bias = 65차원). `pilot_check.py`가 만든다 |

**macOS:** torch와 faiss를 한 프로세스에서 같이 쓰면 segfault나 멈춤이 생긴다. 학습과 검색은 다른 프로세스에서 돌린다.

## 결과

원자료(실험 출력)는 `outputs/<run>/`(git 제외), RQ별 가설·평가 로그와 결론에 쓰는 요약 수치는 [results/rq_log.md](results/rq_log.md).

`etc/`: 이전 제안서(A/B/C), 예전 파일럿, 쓰지 않는 데이터. 참고용.
