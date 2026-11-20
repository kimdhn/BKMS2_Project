# 문서

아래 순서대로 읽는다.

| # | 문서 | 내용 |
|---|------|------|
| 1 | [structure.md](structure.md) | 폴더 구성, 데이터 위치, 환경 |
| 2 | [conventions.md](conventions.md) | 실행·실험·결과물·이름 규칙 |
| 3 | [proposals/proposal_decision.md](proposals/proposal_decision.md) | 제안서 A/B/C 비교와 파일럿 결과 |

## 제안서 (`proposals/`)

| 파일 | 내용 |
|------|------|
| `proposal_a_seen_item_exclusion.pdf` | A: 이미 본 상품 제외 필터 (Johannes) |
| `proposal_b_long_tail_popularity.pdf` | B: ANN이 롱테일을 숨기는가 (Johannes) |
| `proposal_c_retailrocket.md` | C: Retailrocket 행동 종류별 제외 정책 |
| `proposal_decision.md` | 세 제안서 검토와 선택 근거 (파일럿 수치 포함) |

현재 방향: A를 확장해 **같은 세션에서 이미 보여준 추천 결과를 제외하는 연속 추천(페이지네이션)**을 다룬다.
근거 스크립트는 `scripts/pilot_pagination.py`, `scripts/pilot_s4.py`.
