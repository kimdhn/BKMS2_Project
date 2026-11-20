"""Pilot for multi-page recommendation that excludes already-delivered items.

usage: python scripts/pilot_pagination.py [Beauty_and_Personal_Care] [--users 1000]
Compares "fetch once + cache" with per-page HNSW re-search (accumulated exclusion), fixed user vectors.
Uses embeddings from pilot_check.py. Single thread, one query at a time. Run from the repo root.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, time
import numpy as np
import faiss

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Beauty_and_Personal_Care")
ap.add_argument("--users", type=int, default=1000)
args = ap.parse_args()
PAGE, PAGES = 10, 20
emb = f"data/embeddings/{args.category}_bpr64_s42_e20"
U, V = np.load(emb + "_U.npy"), np.load(emb + "_V.npy")

faiss.omp_set_num_threads(8)
hnsw = faiss.IndexHNSWFlat(V.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 200
hnsw.add(V)
flat = faiss.IndexFlatIP(V.shape[1]); flat.add(V)
faiss.omp_set_num_threads(1)
Q = U[np.random.default_rng(0).choice(len(U), args.users, replace=False)]
N = PAGE * PAGES
_, G = flat.search(Q, N)                                         # exact top-N per user

def p50_ms(f):
    t = []
    for q in Q:
        s = time.perf_counter(); f(q[None]); t.append(time.perf_counter() - s)
    return np.median(t) * 1e3

print(f"== {args.category}: {len(V):,} items, {args.users} users, {PAGES} pages x {PAGE}")
print("== exact search, one call (p50 ms): " +
      "  ".join(f"k={k} {p50_ms(lambda q: flat.search(q, k)):.3f}" for k in [PAGE, N]))

print(f"== HNSW one-shot top-{N} (cache): recall vs exact top-{N}, latency")
for ef in [200, 400, 800]:
    hnsw.hnsw.efSearch = ef
    _, A = hnsw.search(Q, N)
    rec = np.mean([len(set(a) & set(g)) / N for a, g in zip(A, G)])
    print(f"   ef={ef:3d}  recall@{N} {rec:.3f}  p50 {p50_ms(lambda q: hnsw.search(q, N)):.3f} ms")

print("== HNSW re-search every page with accumulated exclusion (IDSelector)")
for ef in [16, 64, 256]:
    per_page, total_ms = np.zeros(PAGES), []
    for q in Q:
        shown, t = [], 0.0
        sc_all = V @ q
        for p in range(PAGES):
            sel = faiss.IDSelectorNot(faiss.IDSelectorBatch(np.array(shown, dtype=np.int64))) if shown else None
            params = faiss.SearchParametersHNSW(sel=sel, efSearch=ef)
            s = time.perf_counter(); _, I = hnsw.search(q[None], PAGE, params=params); t += time.perf_counter() - s
            sc = sc_all.copy(); sc[shown] = -np.inf                  # current-state truth for this strategy
            per_page[p] += len(set(I[0]) & set(np.argpartition(-sc, PAGE)[:PAGE])) / PAGE
            shown += [i for i in I[0] if i >= 0]
        total_ms.append(t * 1e3)
    pp = per_page / len(Q)
    print(f"   ef={ef:3d}  {PAGES} pages total p50 {np.median(total_ms):.3f} ms | current-state overlap "
          + " ".join(f"p{p} {pp[p - 1]:.3f}" for p in [1, 5, 10, 20]))

print(f"== score-based quality of one-shot HNSW top-{N} (ef=200): true rank and score ratio per page")
hnsw.hnsw.efSearch = 200
_, A = hnsw.search(Q, N)
S = Q @ V.T
srt = -np.sort(-S, axis=1)
print("   exact score at rank 1/10/100/200/400 (median): "
      + " / ".join(f"{np.median(srt[:, r - 1]):.3f}" for r in [1, 10, 100, 200, 400]))
rank_of = np.argsort(np.argsort(-S, axis=1), axis=1) + 1
r = np.take_along_axis(rank_of, A, 1)
for p in [1, 5, 10, 20]:
    seg = slice((p - 1) * PAGE, p * PAGE)
    ratio = np.mean(np.take_along_axis(S, A[:, seg], 1)) / np.mean(srt[:, seg])
    print(f"   page {p:2d}: true rank median {np.median(r[:, seg]):.0f}, p90 {np.percentile(r[:, seg], 90):.0f}; "
          f"score ratio ANN/exact {ratio:.3f}")
