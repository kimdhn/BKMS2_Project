# CLAUDE.md

문서는 한국어로 쓴다. 개요는 `README.md`, 기준은 최종 프로포절 `docs/proposal.pdf`.

## 프로젝트

BKMS2 텀 프로젝트. Multi-Page Recommendation Retrieval: 이미 보여준 아이템을 제외하며
여러 페이지를 추천할 때, 같은 품질에서 ANN 재검색·캐시·prefetch·exact 전략의 비용 비교.

## 구조

- `scripts/` 진입점, `src/recvec/` 라이브러리 (`session.py`: 세션 실행 공통 base), `setup/`, `docs/proposal.pdf`
- `data/` (5core, embeddings), `outputs/<run>/`, `logs/`, `scratch/<user>/`: git 제외
- `results/`: RQ별 가설·평가 로그와 결론에 쓰는 요약 수치 (`results/rq_log.md`). git 추적
- `etc/`: 지금 방향과 무관한 이전 자료. 새 작업에서 참조하지 않는다

## 규칙

- 스크립트는 repo 루트에서 `python scripts/<name>.py`로 실행한다.
- env는 `bkms`. **torch와 faiss를 한 프로세스에서 같이 쓰지 않는다** (macOS에서 segfault/멈춤).
- latency는 단일 스레드, 쿼리 하나씩. ANN은 같은 임베딩·같은 제외 집합의 exact 결과와 비교한다.
- 비교되는 실험은 한 축만 다르다. 같은 품질에서 비교한다.
- 원자료(실험 출력)는 `outputs/<run>/`에만, 결론에 쓰는 요약 수치와 가설 로그는 `results/`에. 루트에 파일을 두지 않는다.
- 이름은 snake_case. `_final`, `_new`, `_v2` 금지.
