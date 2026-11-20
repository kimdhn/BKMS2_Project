# 규칙

repo를 지금 모양대로 유지하는 규칙.

## 실행

- 모든 스크립트는 **repo 루트에서** 실행한다: `python scripts/<name>.py ...`. 경로는 루트 기준 상대 경로다.
- env는 `bkms`. torch(학습)와 faiss(검색)는 같은 프로세스에서 쓰지 않는다 ([structure.md](structure.md#환경)).
- latency는 단일 스레드(`faiss.omp_set_num_threads(1)`), 쿼리 하나씩 측정한다. 학습과 일괄 검색은 여러 스레드를 써도 된다.
- 오래 걸리는 실행은 `caffeinate -i`로 감싼다 (잠자기 방지).

## 실험

- **비교되는 실험은 한 축만 다르다.** 같은 임베딩, 같은 사용자 표본, 같은 인덱스 build 파라미터.
- ANN 결과는 항상 같은 임베딩·같은 제외 집합의 **exact 결과**와 비교한다.
- 파라미터 값이 아니라 **같은 recall / 같은 latency**에서 비교한다.
- 결과는 평균만이 아니라 history 그룹별로 보고한다.
- 임베딩은 한 번 학습해 `data/embeddings/`에 저장하고 재사용한다. 이름에 데이터, 차원, seed, epoch를 넣는다.

## 결과물

- run의 결과는 `outputs/<run>/`에만 둔다. repo 루트에 파일을 흘리지 않는다.
- `logs/`에는 실행 로그만 둔다.

## 이름

- 소문자 `snake_case`, 하는 일이 드러나는 이름. `_final`, `_new`, `_v2` 금지.
- 데이터 카테고리 이름은 원본 그대로 쓴다 (`Beauty_and_Personal_Care`).

## Git

- `.env`, `data/`, `outputs/`, `logs/`, `scratch/`는 올리지 않는다.
- 파일 하나가 50MB를 넘으면 올리기 전에 상의한다.
