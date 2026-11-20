"""Does in-index exclusion (S4) differ from post-filtering (S2, k+10) on HNSW?

usage: python scripts/pilot_s4.py [Beauty_and_Personal_Care] [--per-group 1500]
Uses embeddings from pilot_check.py. Single thread, one query at a time.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import faiss

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Beauty_and_Personal_Care")
ap.add_argument("--per-group", type=int, default=1500)
args = ap.parse_args()
K, EFS = 10, [16, 32, 64, 128, 256]
faiss.omp_set_num_threads(1)

d = {s: pd.read_json(f"data/5core/{args.category}.{s}.jsonl", lines=True) for s in ["train", "valid"]}
fit = pd.concat([d["train"], d["valid"]])
user_ids = pd.Index(fit.user_id.unique()); item_ids = pd.Index(fit.parent_asin.unique())
fu, fi = user_ids.get_indexer(fit.user_id), item_ids.get_indexer(fit.parent_asin)
X = sp.csr_matrix((np.ones(len(fu), bool), (fu, fi)), shape=(len(user_ids), len(item_ids)))
emb = f"data/embeddings/{args.category}_bpr64_s42_e20"
U, V = np.load(emb + "_U.npy"), np.load(emb + "_V.npy")
hist = np.diff(X.indptr)

# stratified sample: light (4-10) and heavy (51+) users
rng = np.random.default_rng(0)
groups = {"4-10": (4, 10), "11-50": (11, 50), "51+": (51, 10**9)}
sample = {g: rng.choice(np.where((hist >= lo) & (hist <= hi))[0], args.per_group, replace=False)
          for g, (lo, hi) in groups.items()}

hnsw = faiss.IndexHNSWFlat(V.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 200
faiss.omp_set_num_threads(8); hnsw.add(V); faiss.omp_set_num_threads(1)

def setup(u, mode):
    """excluded set and exact filtered top-k for user u"""
    sc = V @ U[u]
    seen = X.indices[X.indptr[u]:X.indptr[u + 1]]
    if mode == "top-ranked":                       # stress anchor: the user's own top-|seen| items
        seen = np.argpartition(-sc, len(seen))[:len(seen)]
    s = sc.copy(); s[seen] = -np.inf
    return seen, set(np.argpartition(-s, K)[:K])

def run(u, seen, truth, strat, ef):
    hnsw.hnsw.efSearch = ef
    q = U[u:u + 1]
    if strat == "S4":
        sel = faiss.IDSelectorNot(faiss.IDSelectorBatch(seen.astype(np.int64)))
        params = faiss.SearchParametersHNSW(sel=sel, efSearch=ef)
        faiss.cvar.hnsw_stats.reset(); t = time.perf_counter()
        _, I = hnsw.search(q, K, params=params)
        t = time.perf_counter() - t; res = [i for i in I[0] if i >= 0]
    else:
        fetch = K + (len(seen) if strat == "S2" else 10)
        faiss.cvar.hnsw_stats.reset(); t = time.perf_counter()
        _, I = hnsw.search(q, fetch)               # traversal depends on efSearch only (IndexHNSW, faiss 1.15)
        t = time.perf_counter() - t
        s = set(seen.tolist()); res = [i for i in I[0] if i >= 0 and i not in s][:K]
    return len(set(res) & truth) / K, len(res) < K, t * 1e3, faiss.cvar.hnsw_stats.ndis

rows = []
for mode in ["real", "top-ranked"]:
    for g, users in sample.items():
        prep = [(u, *setup(u, mode)) for u in users]
        for strat in ["S2", "B10", "S4"]:
            for ef in EFS:
                r = np.array([run(u, seen, truth, strat, ef) for u, seen, truth in prep])
                rows.append((mode, g, strat, ef, r[:, 0].mean(), r[:, 1].mean(),
                             np.median(r[:, 2]), np.percentile(r[:, 2], 95), r[:, 3].mean()))
        print(f"done {mode} {g}", flush=True)

df = pd.DataFrame(rows, columns=["set", "group", "strategy", "ef", "recall", "underfill",
                                 "p50_ms", "p95_ms", "ndis"])
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
print(df.round(4).to_string(index=False))
os.makedirs("outputs/pilot_s4", exist_ok=True); df.to_csv(f"outputs/pilot_s4/{args.category}.csv", index=False)
