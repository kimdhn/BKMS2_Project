"""Common base for multi-page retrieval: data, embeddings, indexes, sessions, ground truth.

One session = PAGES pages of PAGE items for one user. Excluded = seen(u) (train+valid) + items already fetched.
Every serving strategy is `run_session(index, ..., prefetch=B)`: fetch B pages when the buffer is empty.
  B = 1      -> re-search every page        B = PAGES -> one search + cache        1 < B < PAGES -> prefetch + refill
  index = HNSW (ANN, inner product or L2-reduced) or Flat (exact).
Ground truth: exact ranking over items not seen. Page r truth = top-PAGE of it minus what this session delivered.

Self-check: python -m recvec.session [Video_Games]
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
import faiss

PAGE, PAGES = 10, 20
DEPTH = PAGE * PAGES


@dataclass
class Data:
    U: np.ndarray          # (n_users, 65) float32, (p_u, 1)
    V: np.ndarray          # (n_items, 65) float32, (q_i, b_i)
    X: sp.csr_matrix       # seen(u) = train+valid, same id mapping as pilot_check.py
    test_item: np.ndarray  # held-out item per user, -1 if none or cold

    def seen(self, u):
        return self.X.indices[self.X.indptr[u]:self.X.indptr[u + 1]]


def load(category, data_dir="data/5core", emb_tag="bpr64_adam_s42"):
    d = {s: pd.read_json(f"{data_dir}/{category}.{s}.jsonl", lines=True) for s in ["train", "valid", "test"]}
    fit = pd.concat([d["train"], d["valid"]])
    user_ids = pd.Index(fit.user_id.unique()); item_ids = pd.Index(fit.parent_asin.unique())
    fu, fi = user_ids.get_indexer(fit.user_id), item_ids.get_indexer(fit.parent_asin)
    X = sp.csr_matrix((np.ones(len(fu), bool), (fu, fi)), shape=(len(user_ids), len(item_ids)))
    X.sort_indices()
    tu, ti = user_ids.get_indexer(d["test"].user_id), item_ids.get_indexer(d["test"].parent_asin)
    test_item = np.full(len(user_ids), -1, np.int64); test_item[tu[tu >= 0]] = ti[tu >= 0]
    emb = f"data/embeddings/{category}_{emb_tag}"
    U, V = np.load(emb + "_U.npy"), np.load(emb + "_V.npy")
    assert U.shape[0] == len(user_ids) and V.shape[0] == len(item_ids), "embedding ids do not match the data"
    return Data(U, V, X, test_item)


def l2_reduce(U, V):
    """MIPS -> nearest neighbour (Bachrach et al. 2014): v' = [v, sqrt(M^2 - |v|^2)], q' = [q, 0].
    |q' - v'|^2 = |q|^2 + M^2 - 2 q.v, so the L2 ranking equals the inner-product ranking."""
    n2 = (V.astype(np.float64) ** 2).sum(1)
    extra = np.sqrt(np.maximum(n2.max() - n2, 0))
    return (np.hstack([U, np.zeros((len(U), 1))]).astype(np.float32),
            np.hstack([V, extra[:, None]]).astype(np.float32))


def build(V, kind, M=32, ef_construction=200, threads=8):
    """kind: 'flat_ip' | 'hnsw_ip' | 'hnsw_l2' (V already l2_reduce'd for hnsw_l2). Search threads set to 1 after."""
    faiss.omp_set_num_threads(threads)
    if kind == "flat_ip":
        index = faiss.IndexFlatIP(V.shape[1])
    else:
        index = faiss.IndexHNSWFlat(V.shape[1], M, faiss.METRIC_INNER_PRODUCT if kind == "hnsw_ip" else faiss.METRIC_L2)
        index.hnsw.efConstruction = ef_construction
    index.add(V)
    faiss.omp_set_num_threads(1)
    return index


def search_excluding(index, q, k, excluded, ef=None):
    """top-k ids not in `excluded`, filtered inside the index (IDSelector). Returns (ids, ms, ndis)."""
    t = time.perf_counter()
    sel = faiss.IDSelectorNot(faiss.IDSelectorBatch(excluded.astype(np.int64)))
    if isinstance(index, faiss.IndexHNSW):
        params = faiss.SearchParametersHNSW(sel=sel, efSearch=max(ef, k))
        faiss.cvar.hnsw_stats.reset()
    else:
        params = faiss.SearchParameters(sel=sel)
    _, I = index.search(q[None], k, params=params)
    ms = (time.perf_counter() - t) * 1e3
    ndis = faiss.cvar.hnsw_stats.ndis if isinstance(index, faiss.IndexHNSW) else index.ntotal
    ids = I[0]
    return ids[ids >= 0], ms, ndis


def run_session(index, q, seen, prefetch, ef=None, pages=PAGES, ef_later=None):
    """Serve `pages` pages, refilling `prefetch` pages at a time.
    The first fetch uses `ef`; refills use `ef_later` if given, else `ef` (E5: cheaper search after the first fetch).
    Returns delivered ids (pages*PAGE, -1 = under-fill), per-page ms and ndis (charged to the page that fetched),
    and peak buffered-but-not-shown items (session memory)."""
    delivered = np.full(pages * PAGE, -1, np.int64)
    ms, ndis = np.zeros(pages), np.zeros(pages)
    fetched, buf, peak = [], [], 0
    for p in range(pages):
        if len(buf) < PAGE:
            k = min(prefetch, pages - p) * PAGE
            e = ef if p == 0 or ef_later is None else ef_later
            ids, ms[p], ndis[p] = search_excluding(index, q, k, np.concatenate([seen, fetched]).astype(np.int64), e)
            fetched += ids.tolist(); buf += ids.tolist()
            peak = max(peak, len(buf) - PAGE)
        page, buf = buf[:PAGE], buf[PAGE:]
        delivered[p * PAGE:p * PAGE + len(page)] = page
    return delivered, ms, ndis, peak


def ideal(V, u_vec, seen, depth=DEPTH):
    """Exact ranking over unseen items, top `depth` ids in order. Ground truth for every page."""
    sc = V @ u_vec
    sc[seen] = -np.inf
    top = np.argpartition(-sc, depth)[:depth]
    return top[np.argsort(-sc[top])]


def page_metrics(delivered, truth, test_item):
    """Per page r (1..pages): overlap@10 vs current-state truth, cumulative overlap@10r, HR@10r.
    Current-state truth for page r = top-PAGE of `truth` minus items this session delivered before page r;
    it always lies in truth[:PAGE * r], so truth of depth PAGE*pages suffices."""
    pages = len(delivered) // PAGE
    over, cum, hr = np.zeros(pages), np.zeros(pages), np.zeros(pages)
    shown = set()
    for p in range(pages):
        page = delivered[p * PAGE:(p + 1) * PAGE]
        cur = [i for i in truth[:PAGE * (p + 1)] if i not in shown][:PAGE]
        over[p] = len(set(page) & set(cur)) / PAGE
        shown.update(page.tolist())
        upto = delivered[:PAGE * (p + 1)]
        cum[p] = len(set(upto) & set(truth[:PAGE * (p + 1)])) / (PAGE * (p + 1))
        hr[p] = test_item >= 0 and test_item in upto
    return over, cum, hr


def page_scores(delivered, truth, V, q):
    """Per page r: mean exact score q.v of delivered items and of the current-state truth (same truth as page_metrics).
    Kept as two columns so the ratio is taken after averaging over users. nan for an empty page."""
    pages = len(delivered) // PAGE
    got, ideal_ = np.full(pages, np.nan), np.zeros(pages)
    shown = set()
    for p in range(pages):
        page = delivered[p * PAGE:(p + 1) * PAGE]; page = page[page >= 0]
        cur = [i for i in truth[:PAGE * (p + 1)] if i not in shown][:PAGE]
        if len(page):
            got[p] = (V[page] @ q).mean()
        ideal_[p] = (V[cur] @ q).mean()
        shown.update(page.tolist())
    return got, ideal_


if __name__ == "__main__":
    import sys
    cat = sys.argv[1] if len(sys.argv) > 1 else "Video_Games"
    D = load(cat)
    U2, V2 = l2_reduce(D.U, D.V)
    users = np.random.default_rng(0).choice(len(D.U), 30, replace=False)

    # 1. L2 reduction preserves the ranking (exact)
    for u in users[:10]:
        a, b = D.V @ D.U[u], -((V2 - U2[u]) ** 2).sum(1)
        assert np.array_equal(np.argsort(-a)[:50], np.argsort(-b)[:50]) or \
            np.allclose(np.sort(a)[-50:], np.sort(a[np.argsort(-b)[:50]]), atol=1e-5)

    flat = build(D.V, "flat_ip")
    hnsw = build(D.V, "hnsw_ip")
    for u in users:
        q, seen, truth = D.U[u], D.seen(u), ideal(D.V, D.U[u], D.seen(u))
        # 2. exact every page == exact once + cache == ideal list; all overlaps 1
        d1, *_ = run_session(flat, q, seen, prefetch=1)
        d20, _, _, peak = run_session(flat, q, seen, prefetch=PAGES)
        d4, *_ = run_session(flat, q, seen, prefetch=4)
        sc = D.V @ q
        assert np.allclose(sc[d1], sc[truth], atol=1e-5) and np.allclose(sc[d20], sc[d1], atol=1e-5)
        assert np.allclose(sc[d4], sc[d1], atol=1e-5)
        assert not set(d1) & set(seen) and len(set(d1)) == DEPTH and peak == DEPTH - PAGE
        over, cum, _ = page_metrics(d1, truth, D.test_item[u])
        assert over.min() > 0.99 and cum.min() > 0.99, (over, cum)
        # 3. ANN never returns excluded or repeated items
        da, ms, ndis, _ = run_session(hnsw, q, seen, prefetch=1, ef=64)
        da = da[da >= 0]
        assert not set(da) & set(seen) and len(set(da)) == len(da)
    print(f"ok: {cat}, {len(users)} users, {len(D.V):,} items")
