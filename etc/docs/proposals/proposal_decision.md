# BKMS2 Term Project: Proposal 선택과 구체화

작성일 2026-11-04. 모든 수치는 pilot 실행 결과다. 스크립트는 `pilot_check.py`(데이터, BPR, B 관련 지표), `pilot_a.py`(A의 go/no-go), `pilot_rr.py`(Retailrocket)이고, 실행 환경은 conda `bkms`다.

---

## 1. 무엇을 선택할 것인가

**결론: Proposal A (Seen-Item Exclusion)를 선택한다.** 후보는 A, B, 그리고 Retailrocket을 쓰는 `proposal.md` 세 개다. A만 go/no-go를 통과했고, 학습 설정을 바꿔도 결과가 유지되며, 충분한 표본으로 확실한 정량 결과를 이미 하나 얻었다.

| | A: Seen-item exclusion (Amazon) | B: Long-tail popularity (Amazon) | proposal.md: 행동 종류별 제외 (Retailrocket) |
|---|---|---|---|
| go/no-go | **통과.** 세 데이터셋 모두에서 실제 seen 집합의 C@10이 matched random의 25~200배 | **부분적.** ρ(‖v‖, pop)는 VG와 Beauty에서 ≈ 0, Books에서 +0.34. 인기도는 주로 bias에 담김 | **평가 설계 불성립** |
| 표본 | 9.5만~77만 명 전원 | exact top-10 중 head 밖 슬롯이 0.01~1.5% | 평가 사용자 117~309명, 또는 정답 누수 99% |
| 학습 설정 민감도 | 안정적 (Adam/SparseAdam, 20/50 epochs 모두 비슷) | VG에서는 신호가 사라짐, Beauty와 Books에서는 유지 | 해당 없음 |
| 이미 확보한 결과 | `k + max_seen` fetch가 필요량의 40~310배. history에 따른 단조 증가가 세 데이터셋에서 재현됨 | 비인기 버킷의 recall 저하 (아래) | 정책별 품질이 데이터 정의에서 미리 결정됨 |

### 1.1 Pilot 설정

- **Amazon 데이터**: Reviews 2023, 5-core `last_out` split (HF `yufan/amazon2023-user-interactions`). 행 수가 제안서 표와 정확히 일치한다.
- **모델**: 튜토리얼 BPR (64 factors + item bias, 65차원), lr 0.01, reg 0.05, batch 2048, 20 epochs, seed 42. train+valid로 학습하고 test로 평가했다.
- **옵티마이저**: 튜토리얼 원본의 dense Adam과 SparseAdam을 비교했다. 대규모 데이터에서는 SparseAdam이 필수다. Beauty에서 dense Adam은 epoch당 386초, SparseAdam은 40초였다.
- **인덱스**: FAISS `IndexHNSWFlat(65, 32, METRIC_INNER_PRODUCT)`, efConstruction 200. 비교 기준은 `IndexFlatIP`.
- **하드웨어**: Apple M1 Pro (8 cores), 16 GB RAM. latency는 단일 스레드에서 쿼리를 하나씩 측정했다.

### 1.2 B를 선택하지 않는 이유

**(1) 전제가 약하다.** 인기도는 주로 bias 한 차원에 담긴다. norm과 인기도의 상관은 Books에서만 뚜렷하다.

| Spearman ρ(·, popularity) | VG (Adam) | VG (SparseAdam) | Beauty (20 ep) | Beauty (50 ep) | Books |
|---|---|---|---|---|---|
| ‖v‖, 65차원 | −0.11 | +0.06 | −0.02 | +0.06 | **+0.34** |
| ‖q‖, factor 64차원 | +0.27 | +0.48 | +0.44 | +0.49 | +0.54 |
| bias b_i | +0.95 | +0.98 | +0.98 | +0.98 | +0.95 |
| norm 상위 5% 아이템의 상호작용 점유율 | 7.2% | 20.3% | 21.3% | 24.0% | 24.5% |

**(2) 측정할 tail 추천이 거의 없다.** exact top-10 슬롯을 인기도 5분위(head에서 tail 순)로 나누면 다음과 같다.

| | head | 2 | 3 | 4 | tail |
|---|---|---|---|---|---|
| VG (Adam) | 929,467 | 15,425 | 1,827 | 893 | 8 |
| VG (SparseAdam) | 935,739 | 11,790 | 70 | 21 | 0 |
| Beauty | 7,294,870 | 881 | 9 | 0 | 0 |
| Books | 7,754,223 | 7,548 | 1,728 | 162 | 39 |

모델이 추천하지 않는 tail은 인덱스가 숨길 수도 없다. head 밖 슬롯은 전체의 0.01~1.5%다.

**(3) 공정하게 말하면, B의 H1 신호는 큰 데이터셋에서 재현된다.** HNSW ef=16 결과다.

| | 전체 recall | 버킷 2 recall | 버킷 3 recall |
|---|---|---|---|
| VG (Adam) | 0.974 | 0.86 | 0.66 |
| VG (SparseAdam) | 0.987 | 0.96 | 0.97 |
| Beauty (20 ep) | 0.962 | 0.55 | 0.11 (n=9) |
| Beauty (50 ep) | 0.957 | 0.37 | 0.00 (n=11) |
| Books | 0.942 | 0.55 | 0.14 |

Books에서는 ef=512에서도 tail share가 exact 0.0012에서 HNSW 0.0009로 줄어든다(−25%).

그래도 A를 고르는 이유는 다음과 같다.
- 이 신호가 걸린 슬롯이 전체의 1% 미만이라, 사용자가 보는 노출 지표의 절대 차이는 작다. coverage는 Books 0.0213 → 0.0200, Beauty 0.0096 → 0.0083이다.
- **rank artifact를 배제하지 못했다.** 비인기 아이템은 exact top-10에서 주로 경계 근처(rank 9~10)에 있을 가능성이 높고, ANN은 원래 경계 근처를 잘 놓친다. 이를 통제하는 분석(miss ~ norm + popularity + rank 회귀)이 B의 첫 단계가 되어야 한다.
- VG에서는 옵티마이저 하나에 신호가 사라진다.

**B가 대안이 될 수 있는 조건.** Books를 메인으로 두고, rank를 통제한 뒤에도 버킷 효과가 남는 경우다. 팀 논의에서 이 점은 열어 둔다.

### 1.3 proposal.md (Retailrocket)를 선택하지 않는 이유

데이터: 이벤트 2,756,101건(view 266만, addtocart 69,332, transaction 22,457), 방문자 140만 명(**71%가 이벤트 1건뿐**), 아이템 235K개.

| Split | 평가 사용자 | exclude-all이 정답 제거 | cart+bought 제외 시 | bought만 제외 시 |
|---|---|---|---|---|
| 전역 cutoff, 마지막 14일 (제안서 방식) | **199** | 25% | 11% | 5% |
| 전역 cutoff, 마지막 28일 | **309** | 24% | 8% | 4% |
| 사용자별, 마지막 구매 직전 | 11,616 | **99%** | **89%** | 5% |
| 사용자별, 구매 24시간 전까지의 이력만 | 2,499 | 46% | 15% | 4% |

- 전역 시간 split에서는 평가 사용자가 수백 명이다. HR@10 ≈ 1~3%이므로 정답을 맞히는 사용자가 몇 명뿐이고, 정책 간 HR 비교는 noise에 묻힌다.
- 사용자별 split에서는 정답의 84%가 이미 장바구니에 있다. 그래서 정책별 품질이 실험 전부터 데이터 정의로 정해진다.
- ANN 쪽 질문은 A와 같지만 제외 목록 중앙값이 0~2개로 더 작다.
- **유일하게 살릴 부분은 "행동 종류별 제외 정책"이라는 아이디어**다. 다만 Amazon에는 행동 종류가 없으므로 A의 future work로만 언급한다.

### 1.4 A의 약점과 대응

실제 seen 집합은 평균적으로 랭킹 상위에 약하게만 몰려 있고, 카탈로그가 클수록 더 약하다. correlation position은 VG 0.057, Beauty 0.013, Books 0.020이다. 그래서 "k + |seen(u)|이면 충분하다"는 예측 가능한 결론으로 끝날 위험이 있다. 대응은 다음과 같다.

1. 상관이 **history 길이에 따라 커진다**는 관찰을 메인 질문으로 삼는다. 이 경향은 세 데이터셋 모두에서 나타난다. C@10 기준으로 4–5개 그룹에서 51개 이상 그룹으로 갈 때 VG는 0.059 → 0.209, Beauty는 0.012 → 0.069, Books는 0.019 → 0.082다.
2. 그 측정 결과를 그대로 쓰는 **history-aware buffer(S5)**를 제안하고 검증해서, 측정이 실용 규칙으로 이어지게 만든다.
3. heavy user가 많은 **Books**를 메인 데이터셋으로 올린다.

### 1.5 공통 관찰

- **Beauty의 BPR은 sanity check에 실패한다.** HR@10이 20 epochs에서 0.0074, 50 epochs에서 0.0080으로 most-popular 0.0093보다 낮다. epoch을 늘려도 해결되지 않으므로 lr, reg, factor 수를 valid로 튜닝해야 한다. VG(0.0367 vs 0.0249)와 Books(0.0090 vs 0.0051)는 통과했다.
- macOS에서 pip로 설치한 torch와 faiss는 한 프로세스 안에서 충돌한다(segfault 또는 hang). 그래서 학습과 검색을 별도 프로세스로 분리했다.

---

## 2. Motivation

추천 파이프라인(overview slides 6–9)은 BPR로 user vector와 item vector를 학습하고, item vector로 인덱스를 만든 뒤 user vector로 검색한다. top-k를 보여주기 전에는 **사용자가 이미 상호작용한 아이템을 제거한다**(overview slide 7, step 3). 벡터 검색의 용어로 말하면 이것은 `item_id NOT IN seen(u)` 조건을 건 filtered search다. Lecture 13 slide 36도 "not bought"와 "no repeats"를 추천의 대표 필터로 든다. 튜토리얼은 모든 사용자에게 `k + max_seen`개를 가져온 뒤 seen 아이템을 버린다. 가장 heavy한 사용자 기준으로 정한 크기다.

이 필터는 기존 filtered-search 연구가 다루지 않는 성질을 가진다.

1. **통과율이 극단적으로 높다.** 기존 벤치마크는 selectivity 1~90%에서 상관을 합성한다(Lu et al., SIGMOD 2026). 이 필터는 99.99% 이상을 통과시킨다. Beauty 중앙값 사용자는 208K개 중 6개만 제외한다.
2. **상관이 학습에서 자연스럽게 생긴다.** BPR은 관측 아이템을 미관측 아이템보다 높게 점수 매기도록 학습하므로, 제외 대상이 그 사용자 랭킹의 상위에 몰릴 수 있다. 같은 통과율이라도 상관이 있으면 검색 결과가 달라진다(Lecture 11 slide 42).
3. **크기와 상관 정도가 사용자마다 다르다.** 제외 개수는 4개부터 2,350개(Beauty), 3,133개(Books)까지 퍼져 있다. Pilot 결과, 실제 seen 집합이 필터 없는 top-10에 들어가는 비율(C@10)은 history 4–5개 사용자에서 51개 이상 사용자로 갈 때 Beauty 0.012 → 0.069, Books 0.019 → 0.082로 **history가 길수록 4~6배 커진다**. 같은 크기의 matched random 집합보다는 40~200배 높다.

그래서 하나의 고정 over-fetch로는 모든 사용자를 맞출 수 없다. light user에게는 과하고, heavy user에게는 부족할 수 있다. 이 연구는 **필터와 랭킹의 상관이 사용자에 따라 어떻게 분포하는지 측정하고, 그 측정을 fetch 크기 결정과 인덱스 선택으로 연결한다.**

**주장하지 않는 것.** 통과율이 매우 높기 때문에 `k + |seen(u)|`는 이미 안전하다. 이 연구의 질문은 정확도가 아니라 **비용과 robustness**다.

---

## 3. Research Question

**Main question.** seen-item 필터와 사용자 랭킹 사이의 상관은 사용자의 history 길이에 따라 어떻게 달라지는가? 그리고 그 차이는 ANN 기반 추천의 fetch 크기, 탐색 비용, under-fill로 어떻게 이어지는가?

**핵심 양: required fetch depth d(u).** 필터 없는 exact 랭킹에서 k번째 unseen 아이템의 순위다. 이 값을 아는 oracle이라면 d(u)개만 가져오면 된다. 범위는 k ≤ d(u) ≤ k + |seen(u)|다.

| ID | 질문 | 가설 | Pilot 근거 |
|---|---|---|---|
| **RQ1: 필터의 성질** | 실제 seen 집합은 사용자 랭킹 상위에 얼마나 몰려 있고, 이것은 history 길이와 데이터셋에 따라 어떻게 달라지는가? | H1: C@10(real)이 matched random보다 뚜렷하게 높고, history가 길수록 단조 증가한다. d(u)−k의 상위 분위수도 history와 함께 커진다. | 세 데이터셋 모두 단조 증가 (Books 0.019 → 0.082). d(u)−k의 p95는 Books 1 → 4 |
| **RQ2: post-filter 비용** | 고정 버퍼, 사용자별 버퍼, history-aware 버퍼는 d(u)를 얼마나 초과하는가(낭비)? 언제 결과가 k개에 못 미치는가(under-fill)? | H2: `k + max_seen`은 d(u)의 수백 배를 가져온다. S2는 heavy user에서 평균 \|seen\| ≈ 110~120개를 낭비한다. history-aware 버퍼(S5)는 k + 1~4개만 가져오면서 under-fill은 S2와 비슷하다. | `k + max_seen` ÷ d(u): VG 39~47배, Beauty 221~235배, Books 291~312배 |
| **RQ3: in-index 필터의 메커니즘** | 제외 아이템이 랜덤 위치에서 랭킹 상위로 옮겨 갈 때, HNSW와 IVF가 목표 recall을 맞추는 데 필요한 탐색량은 어떻게 변하는가? | H3: (a) HNSW에서는 필요한 efSearch가 상위 제외 아이템 수와 함께 증가한다. (b) IVF에서는 필요한 nprobe가 거의 변하지 않는다. | (a)의 메커니즘을 FAISS 소스로 확인 (아래) |

**H3(a)의 코드 근거** (FAISS v1.15.1 `faiss/impl/HNSW.cpp`, `search_from_candidates`). `IDSelector`를 통과하지 못한 노드는 결과 heap에 들어가지 않지만 `candidates.push(idx, dis)`로 후보 heap에는 들어간다. 즉 탐색 경로로 쓰이면서 efSearch 크기의 후보 슬롯을 차지한다. 반면 IVF는 list를 스캔하다가 제외 아이템을 건너뛰기만 한다.

**품질 확인 (sanity check, 별도 RQ 아님).** filtered recall ≥ 0.95에서는 전략 간 HR@10과 NDCG@10 차이가 신뢰구간 안에 있음을 확인한다.

**Ground truth (가이드라인 요구사항).** 사용자마다 같은 임베딩과 같은 제외 집합으로, seen(u)를 제외한 전체 아이템에 대한 inner product exact top-k를 구한다. 모든 ANN 결과는 이 filtered exact list와 비교한다.

**기여.**
1. 자연 발생 필터의 상관을 **history 그룹별로 측정**한 결과. 제외 집합 크기를 같게 둔 두 기준점(matched random은 상관 0, top-ranked는 상관 최대) 사이의 correlation scale로 나타낸다.
2. 그 측정을 그대로 쓰는 **history-aware buffer (S5)**와, oracle d(u) 대비 낭비 분석.
3. 실무용 **decision table**: history 그룹 × 인덱스 × 데이터셋별로 권장 전략과 탐색 파라미터.

---

## 4. 데이터셋

Amazon Reviews 2023, 공식 5-core leave-one-out split (`benchmark/5core/last_out`, HF `yufan/amazon2023-user-interactions`). 세 데이터셋 모두 `data/5core/`에 받아 두었다.

| Category | Users | Items (train+valid) | Interactions | \|seen(u)\| median / p95 / p99 / max | 역할 |
|---|---|---|---|---|---|
| Video_Games | 94,762 | 25,600 | 814,586 | 5 / 18 / 37 / 472 | 개발과 코드 검증 |
| Beauty_and_Personal_Care | 729,576 | 207,622 | 6,624,441 | 6 / 18 / 40 / 2,350 | 메인 1 |
| Books | 776,370 | 495,063 | 9,488,297 | 6 / 31 / 85 / 3,133 | **메인 2: heavy user, 규모** |

- **seen(u)**: 사용자의 train+valid 아이템(최소 4개). 튜토리얼의 `max_seen`은 train만 기준으로 하므로 train+valid로 다시 계산한다.
- **인기도**: train+valid 상호작용 수. matched random 집합을 만들 때 쓴다.
- **선택 근거.**
  - 아이템 10K개 이상이어야 HNSW가 exact보다 의미 있게 빠르다(overview slide 12). Beauty에서 exact p50은 1.28 ms, HNSW ef=64는 0.037 ms(recall 0.984)다.
  - 5-core leave-one-out은 BPR 같은 비순차 모델의 표준 split이다.
  - Books는 history p99가 85로 heavy user 표본이 가장 많아 RQ1과 RQ2의 상위 그룹을 받쳐 준다.
- **누수 없음.** 각 (user, item) 쌍은 한 번만 등장하므로 test 아이템이 seen(u)에 포함될 수 없다. 사용자당 test 아이템은 1개다. cold test 아이템은 VG 69개, Beauty 143개다.
- **한계.** 중앙값 사용자는 6개만 제외하므로 효과는 heavy user에 집중된다. 모든 결과를 history 그룹별로 보고하고, 쿼리 샘플에서 heavy user를 over-sample한다. 5-core 필터링으로 history 4개 미만 사용자는 데이터에 없다.

---

## 5. 실험 계획 및 Metric

### 5.1 임베딩

- 튜토리얼 BPR (SparseAdam), 64 factors + bias = 65차원. user 쪽에는 상수 1을 붙인다.
- valid로 epochs, lr, reg를 튜닝한 뒤 train+valid로 재학습한다. **sanity check: exact HR@10 > most-popular.**
- seed를 고정하고, 데이터셋마다 한 번 학습해 `.npy`로 저장한 뒤 모든 실험에서 재사용한다.
- **학습 설정에 대한 robustness 점검**: 실험 축이 아니라 점검 항목으로만 둔다. Pilot에서 correlation position은 VG의 Adam/SparseAdam이 0.049/0.057, Beauty의 20/50 epochs가 0.013/0.014로 거의 변하지 않았다. 그래서 별도 실험 축으로 키울 이유가 없다. 튜닝 후 최종 모델에서 같은 점검을 한 번만 반복한다.

### 5.2 비교 대상

**제외 전략**

| ID | 전략 | Fetch 크기 | 예상 약점 |
|---|---|---|---|
| S0 | Exact filtered (정답) | 전체 아이템 점수 계산 후 masking | 카탈로그 크기에 선형 비용 |
| S1 | Fixed over-fetch (튜토리얼) | k + max_seen | light user에게 최대 낭비 |
| S1′ | Small fixed buffer | k + B, B = \|seen\|의 p95 (VG 18, Beauty 18, Books 31) | heavy user에서 under-fill |
| S2 | Per-user over-fetch | k + \|seen(u)\| | seen이 상위에 없으면 낭비 |
| **S5** | **History-aware buffer (제안)** | k + q₉₅(d−k \| 그룹(u)). valid 사용자에서 추정하고 test 사용자에 적용 | 그룹 경계 근처 사용자, 분포 이동 |
| S4 | In-index exclusion | `IDSelectorNot(IDSelectorBatch(seen))`를 `SearchParametersHNSW/IVF`에 전달 | HNSW 후보 슬롯 잠식 (H3a) |

(원래 계획의 S3 iterative fetch는 뺀다. 파일럿에서 d(u)−k가 매우 작아 S2와 결과가 거의 같을 것으로 예상하기 때문이다.)

**인덱스 (FAISS, inner product)**

| Index | Build (고정) | Sweep |
|---|---|---|
| `IndexFlatIP` | 없음 | 없음 (S0와 d(u) 계산) |
| `IndexHNSWFlat` | M = 32, efConstruction = 200 | efSearch 16 ~ 4096 (2의 거듭제곱). fetch 크기보다 작게 두지 않는다. Books의 S1은 fetch가 3,143개라 4096까지 필요하다. |
| `IndexIVFFlat` | nlist ≈ 4√N | nprobe 1 ~ 256 |

**제외 집합 (사용자별 크기 동일)**

- **real**: seen(u)
- **matched random**: seen 아이템 각각을 같은 인기도 decile의 unseen 아이템으로 치환한다(개인화된 상관 = 0). uniform random은 쓰지 않는다. 208K개 중 6개를 무작위로 고르면 top-10에 거의 들어오지 않아 "필터 없음"과 같아지기 때문이다.
- **top-ranked**: 사용자의 exact 랭킹 상위 |seen(u)|개(상관 최대). 결론의 근거가 아니라 RQ3의 stress test 기준점으로만 쓴다.

### 5.3 통제 변수와 공정 비교

| 변수 | 값 |
|---|---|
| 제외 집합 | real / matched random / top-ranked |
| History 그룹 | 4–5, 6–10, 11–25, 26–50, 51+ |
| 전략 | S1, S1′, S2, S5, S4 (정답은 S0) |
| 인덱스 | HNSW (efSearch), IVF (nprobe) |
| k | 10 (기본), 100 (시간이 남으면) |
| 데이터셋 | Beauty, Books (메인), Video_Games (개발) |

- **공정 비교.** 파라미터 값이 같은 지점이 아니라 **filtered recall이 같은 지점(0.90, 0.95)과 p95 latency가 같은 지점**에서 비교한다. grid 사이 값은 efSearch를 이분 탐색해 맞춘다.
- **고정하는 것.** 임베딩, scoring 함수, build 파라미터, 하드웨어, 한 번에 쿼리 하나(online serving), 단일 스레드(`faiss.omp_set_num_threads(1)`, BLAS 스레드 1), warm cache. FAISS 통계 카운터는 쿼리마다 reset한다. timing은 3회 반복해 median과 p95를 쓴다. 인덱스는 삽입 순서를 셔플해 3회 build한다(FAISS HNSW의 RNG seed가 내부에 고정되어 있기 때문이다).
- **쿼리 샘플.** 파라미터 sweep은 history 그룹별 층화 샘플(약 20,000명, heavy user over-sample)로 한다. 품질과 낭비 지표는 선택한 operating point에서 전체 test 사용자로 계산한다.
- **Minimal core study.** S0, S1, S2, S5, S4 × HNSW와 IVF × Beauty와 Books, k=10, real과 matched random 집합만.
- **범위에서 제외.** Qdrant와 pgvector 확장(원래의 RQ5), Retailrocket과 행동 종류별 정책(future work).

### 5.4 Metric

| Metric | 정의 | 이유 | RQ |
|---|---|---|---|
| Normalized contamination C@k | \|제외 집합 ∩ exact 필터 없는 top-k\| / min(\|제외 집합\|, k) | 제외 집합이 랭킹 상위를 얼마나 차지하는가 | RQ1 |
| Correlation position | (C@k_real − C@k_rand) / (1 − C@k_rand) | real 필터를 0(random)~1(top-ranked) 척도에 위치시킴 | RQ1, RQ3 |
| Required fetch depth d(u) | 필터 없는 exact 랭킹에서 k번째 unseen 아이템의 순위 | oracle 최소 작업량 | RQ1, RQ2 |
| Wasted fetch | 가져온 후보 수 − d(u) | 하드웨어와 무관한 직접 비용 | RQ2 |
| Under-fill rate | 유효 결과가 k개 미만인 쿼리 비율 | S1′, S5, S4(낮은 ef), IVF(낮은 nprobe)의 실패 | RQ2, RQ3 |
| Filtered recall@k | \|ANN ∩ S0\| / k | 가이드라인이 요구하는 검색 품질 | RQ2, RQ3 |
| 필요 efSearch / nprobe | filtered recall 0.95를 달성하는 최소값 | in-index 필터의 메커니즘 지표 | RQ3 |
| Distance computations | FAISS `hnsw_stats.ndis`, `indexIVF_stats` | latency 차이의 메커니즘 설명 (Python 오버헤드와 무관) | RQ2, RQ3 |
| Latency p50 / p95 | ms/query, 단일 스레드 | 실제 비용. heavy user가 tail을 만들므로 p95 | RQ2, RQ3 |
| HR@10, NDCG@10 | held-out test 아이템 기준, 사용자 단위 paired bootstrap 95% CI | 품질 sanity check (exact HR ≈ 1~4%라 noise가 큼) | 확인용 |
| Build time, memory | 인덱스와 데이터셋마다 1회 | 맥락 | all |

모든 결과는 평균만이 아니라 **history 그룹별로** 보고한다("measure the slices", Lecture 12 slide 47).

**최종 보고서의 그림 계획**
1. 데이터셋 × history 그룹별 C@10 (real vs matched random) → RQ1
2. 그룹별 d(u)−k 분포 위에 각 전략의 fetch 크기를 겹친 그림 → RQ2 (낭비와 under-fill)
3. 전략별 filtered recall–p95 latency 곡선, history 그룹별 → RQ2
4. 제외 집합 3종에서 HNSW에 필요한 efSearch와 IVF에 필요한 nprobe → RQ3

**최종 산출물 (decision table).** history 그룹 × 인덱스 × 데이터셋마다 filtered recall ≥ 0.95를 가장 낮은 p95 latency로 달성하는 전략과 파라미터, 그리고 튜토리얼의 `k + max_seen` 대비 절감량.

### 5.5 일정

| 기간 | 할 일 |
|---|---|
| 11/3 – 11/4 | Pilot (완료): 데이터, BPR, go/no-go |
| 11/5 (목) | Proposal 발표 |
| 11/6 – 11/21 | Beauty와 Books BPR 튜닝, ground truth와 d(u), 제외 집합 3종. RQ1 전체, RQ2 (S1, S1′, S2, S5) |
| 11/22 (일) 23:59 | Progress report: RQ1 결과, 첫 recall–latency 결과 |
| 11/23 – 12/6 | RQ3 (S4 × HNSW/IVF × 제외 집합 3종), decision table, 최종 모델에서 robustness 점검 |
| 12/10 (목) | 최종 발표 |

### 5.6 Pilot 결과 (발표 slide 5용)

**Video_Games** (SparseAdam BPR, 20 epochs)
- HR@10: BPR 0.0367 vs most-popular 0.0249
- latency: exact p50 0.141 ms, HNSW ef=64는 0.026 ms (recall 0.997)

| History 그룹 | Users | C@10 real | C@10 matched random | d(u)−k mean / p95 / max | `k + max_seen` ÷ d(u) |
|---|---|---|---|---|---|
| 4–5 | 48,624 | 0.059 | 0.002 | 0.26 / 1 / 5 | 47× |
| 6–10 | 32,212 | 0.053 | 0.002 | 0.40 / 2 / 8 | 47× |
| 11–25 | 11,694 | 0.066 | 0.003 | 0.71 / 3 / 13 | 45× |
| 26–50 | 1,779 | 0.119 | 0.007 | 1.35 / 4 / 18 | 43× |
| 51+ | 453 | 0.209 | 0.013 | 2.68 / 7 / 23 | 39× |
| 전체 | 94,762 | 0.060 | 0.002 | correlation position **0.057** | |

(dense Adam 임베딩에서도 correlation position은 0.049로 거의 같다.)

**Beauty_and_Personal_Care** (SparseAdam BPR, 20 epochs, 튜닝 전)
- HR@10: BPR 0.0074 vs most-popular 0.0093 (sanity check 실패)
- latency: exact p50 1.28 ms, HNSW ef=64는 0.037 ms (recall 0.984)

| History 그룹 | Users | C@10 real | C@10 matched random | d(u)−k mean / p95 / max | `k + max_seen` ÷ d(u) |
|---|---|---|---|---|---|
| 4–5 | 361,387 | 0.012 | 0.0003 | 0.05 / 1 / 4 | 235× |
| 6–10 | 255,316 | 0.011 | 0.0003 | 0.08 / 1 / 8 | 234× |
| 11–25 | 95,440 | 0.015 | 0.0004 | 0.15 / 1 / 6 | 233× |
| 26–50 | 12,627 | 0.029 | 0.0009 | 0.30 / 1 / 6 | 230× |
| 51+ | 4,806 | 0.069 | 0.0017 | 0.77 / 3 / 16 | 221× |
| 전체 | 729,576 | 0.013 | 0.0003 | correlation position **0.013** | |

**Beauty, 50 epochs** (sanity check 재확인과 robustness 점검)
- HR@10: BPR 0.0080 vs most-popular 0.0093. 여전히 실패하므로 epoch 수가 원인이 아니고 튜닝이 필요하다.
- correlation position 0.014 (20 epochs에서는 0.013). 51+ 그룹 C@10은 0.071 (0.069). 결과는 거의 같다.

**Books** (SparseAdam BPR, 20 epochs)
- HR@10: BPR 0.0090 vs most-popular 0.0051 (통과)
- latency: exact p50 2.88 ms, HNSW ef=64는 0.056 ms (recall 0.982)

| History 그룹 | Users | C@10 real | C@10 matched random | d(u)−k mean / p95 / max | `k + max_seen` ÷ d(u) |
|---|---|---|---|---|---|
| 4–5 | 318,230 | 0.019 | 0.0001 | 0.08 / 1 / 5 | 312× |
| 6–10 | 266,115 | 0.017 | 0.0001 | 0.13 / 1 / 10 | 311× |
| 11–25 | 140,738 | 0.021 | 0.0002 | 0.22 / 1 / 22 | 309× |
| 26–50 | 33,582 | 0.038 | 0.0003 | 0.42 / 2 / 34 | 304× |
| 51+ | 17,705 | 0.082 | 0.0010 | 0.96 / 4 / 32 | 291× |
| 전체 | 776,370 | 0.021 | 0.0001 | correlation position **0.020** | |

**Pilot 요약 (slide 5)**
- 실제 seen 필터의 상관은 평균적으로 약하다(correlation position 0.01~0.06).
- 하지만 history가 길수록 4~6배 강해진다.
- d(u)−k는 heavy user에서도 p95가 4 이하이므로, 튜토리얼의 `k + max_seen`은 필요량의 200~300배를 가져온다.
- d(u)−k의 최댓값(Books 34)은 S5 같은 분위수 기반 버퍼에서 under-fill이 생기는 원인이 된다. 이것을 RQ2에서 측정한다.

### 5.7 리스크와 대응

| 리스크 | 대응 |
|---|---|
| 실제 필터가 matched random처럼 동작 | 파일럿에서 해당 없음 확인 (세 데이터셋에서 25~200배 차이) |
| 결론이 뻔함 ("k + \|seen\|이면 충분") | history 그룹별 상관을 메인 질문으로, S5로 실용 규칙을 도출, RQ3 메커니즘 분석 |
| 실제 필터의 상관이 약해 RQ3에서 real 집합의 효과가 작음 | 예상된 결과다. 메커니즘은 top-ranked 기준점으로 보이고, real 집합은 그 척도 위 어디에 있는지(0.01~0.06)로 해석한다 |
| 상관의 크기가 모델에 의존 | 파일럿에서 옵티마이저와 epoch 수에 둔감함을 확인. 최종 모델에서 한 번 더 점검 |
| heavy 그룹 표본이 작음 (VG 51+ 그룹 453명) | Books를 메인으로, 필요하면 상위 그룹 병합 |
| BPR 품질이 약함 (Beauty sanity check 실패) | valid로 튜닝, most-popular baseline 보고 |
| Python 오버헤드가 차이를 가림 | distance computations와 wasted fetch를 함께 보고 |
| 시간 부족 | minimal core study만 수행 |
