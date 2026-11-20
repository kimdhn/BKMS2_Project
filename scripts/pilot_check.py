"""Pilot for Proposal B: data stats, BPR, norm-popularity correlation, HNSW vs exact.

usage: python scripts/pilot_check.py [Video_Games] [--epochs 20]
Run in the `bkms` conda env (faiss + torch). Embeddings are cached in data/embeddings/; delete them to retrain. Run from the repo root.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"     # faiss + torch OpenMP on macOS
import argparse, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Video_Games")
ap.add_argument("--data-dir", default="data/5core")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()
K, SEED = 10, 42

# ---------- 1. data ----------
d = {s: pd.read_json(f"{args.data_dir}/{args.category}.{s}.jsonl", lines=True) for s in ["train", "valid", "test"]}
fit = pd.concat([d["train"], d["valid"]])        # proposal: final model on train + valid
user_ids = pd.Index(fit.user_id.unique()); item_ids = pd.Index(fit.parent_asin.unique())
fu, fi = user_ids.get_indexer(fit.user_id), item_ids.get_indexer(fit.parent_asin)
tu, ti = user_ids.get_indexer(d["test"].user_id), item_ids.get_indexer(d["test"].parent_asin)
n_users, n_items = len(user_ids), len(item_ids)
X = sp.csr_matrix((np.ones(len(fu), np.float32), (fu, fi)), shape=(n_users, n_items))
pop = np.asarray(X.sum(0)).ravel()
hist = np.diff(X.indptr)

def gini(x):
    x = np.sort(x); n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())

order = np.lexsort((np.arange(n_items), -pop))   # popularity desc, ties by item id
head = np.zeros(n_items, bool); head[order[: n_items // 5]] = True
print(f"== {args.category}: users {n_users:,}  items {n_items:,}  train+valid {len(fit):,}  test {len(tu):,}")
print(f"   test items unseen in train+valid: {(ti < 0).sum()}  | history len median {np.median(hist):.0f}, max {hist.max()}")
print(f"   popularity: min {pop.min():.0f}, median {np.median(pop):.0f}, max {pop.max():.0f}, gini {gini(pop):.3f}")
print(f"   head (top 20% items) holds {pop[head].sum() / pop.sum():.1%} of interactions; "
      f"items tied at min popularity: {(pop == pop.min()).mean():.1%}")

# ---------- 2. BPR (tutorial model, same loss) ----------
emb = f"data/embeddings/{args.category}_bpr64_s{SEED}_e{args.epochs}"
if os.path.exists(emb + "_U.npy"):
    U, V = np.load(emb + "_U.npy"), np.load(emb + "_V.npy")
    print("loaded", emb)
else:
    # torch and pip faiss each ship libomp and crash/hang in one process on macOS:
    # train here, save, then restart this script, which loads the cache and uses faiss only
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    E = lambda n, d: torch.nn.Embedding(n, d, sparse=True)   # sparse: update only rows in the batch
    P, Q, B = E(n_users, 64), E(n_items, 64), E(n_items, 1)
    torch.nn.init.normal_(P.weight, std=0.1); torch.nn.init.normal_(Q.weight, std=0.1); torch.nn.init.zeros_(B.weight)
    opt = torch.optim.SparseAdam([*P.parameters(), *Q.parameters(), *B.parameters()], lr=0.01)
    seen_key = np.sort(fu.astype(np.int64) * n_items + fi)
    tu_t, ti_t = torch.as_tensor(fu, dtype=torch.long), torch.as_tensor(fi, dtype=torch.long)
    bs, reg, n = 2048, 0.05, len(fu)

    def negatives(u):                             # uniform, resample seen pairs (vectorized)
        j = np.random.randint(0, n_items, len(u))
        while True:
            key = u * n_items + j
            pos = np.minimum(np.searchsorted(seen_key, key), len(seen_key) - 1)
            bad = seen_key[pos] == key
            if not bad.any(): return torch.as_tensor(j)
            j[bad] = np.random.randint(0, n_items, bad.sum())

    np.random.seed(SEED); t0 = time.perf_counter()
    for ep in range(args.epochs):
        perm, total = torch.randperm(n), 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]; u, i = tu_t[idx], ti_t[idx]; j = negatives(u.numpy().astype(np.int64))
            pu, qi, qj, bi, bj = P(u), Q(i), Q(j), B(i).squeeze(-1), B(j).squeeze(-1)
            x = (pu * qi).sum(-1) + bi - (pu * qj).sum(-1) - bj
            l2 = (pu ** 2).sum() + (qi ** 2).sum() + (qj ** 2).sum() + (bi ** 2).sum() + (bj ** 2).sum()
            loss = -torch.nn.functional.logsigmoid(x).mean() + reg * l2 / len(idx)
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(idx)
        print(f"   epoch {ep + 1:2d}  loss {total / n:.4f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    with torch.no_grad():
        U = np.hstack([P.weight.numpy(), np.ones((n_users, 1))]).astype(np.float32)      # (p_u, 1)
        V = np.hstack([Q.weight.numpy(), B.weight.numpy()]).astype(np.float32)           # (q_i, b_i)
    os.makedirs("data/embeddings", exist_ok=True); np.save(emb + "_U.npy", U); np.save(emb + "_V.npy", V)
    sys.stdout.flush(); os.execv(sys.executable, [sys.executable] + sys.argv)

import faiss
faiss.omp_set_num_threads(args.threads)

# ---------- 3. RQ0 go/no-go: norm vs popularity ----------
norm65, norm64, bias = np.linalg.norm(V, axis=1), np.linalg.norm(V[:, :64], axis=1), V[:, 64]
print("== RQ0 Spearman rho with popularity:")
for name, x in [("||v|| (65d)", norm65), ("||q|| (64d)", norm64), ("bias b_i", bias)]:
    print(f"   {name:12s} {spearmanr(x, pop)[0]:+.3f}")
top5 = norm65 >= np.quantile(norm65, 0.95)
print(f"   top-5%-norm items hold {pop[top5].sum() / pop.sum():.1%} of interactions")

# ---------- 4. exact HR/NDCG@10 vs most-popular (seen = train+valid excluded) ----------
def topk_exact_unseen(users, k=K, bs=max(64, 50_000_000 // n_items)):   # ~200 MB score block
    out = np.empty((len(users), k), np.int64)
    for s in range(0, len(users), bs):
        uu = users[s:s + bs]; sc = U[uu] @ V.T
        sub = X[uu]; sc[np.repeat(np.arange(len(uu)), np.diff(sub.indptr)), sub.indices] = -np.inf
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        out[s:s + bs] = np.take_along_axis(top, np.argsort(-np.take_along_axis(sc, top, 1), 1), 1)
    return out

def hr_ndcg(recs):
    hit = recs == ti[:, None]; rank = hit.argmax(1)
    return hit.any(1).mean(), np.where(hit.any(1), 1 / np.log2(rank + 2), 0).mean()

rec_exact = topk_exact_unseen(tu)
pop_rank = np.argsort(-pop, kind="stable")
rec_pop = np.array([[i for i in pop_rank[:K + hist[u]] if i not in set(X.indices[X.indptr[u]:X.indptr[u + 1]])][:K]
                    for u in tu])
for name, r in [("most-popular", rec_pop), ("BPR exact", rec_exact)]:
    print(f"== {name:12s} HR@10 {hr_ndcg(r)[0]:.4f}  NDCG@10 {hr_ndcg(r)[1]:.4f}")

# ---------- 5. HNSW-IP vs exact: recall, latency, popularity-stratified recall ----------
# index-level recall: raw top-k from the index vs IndexFlatIP top-k (no seen filtering)
bucket = np.empty(n_items, int); bucket[order] = np.arange(n_items) * 5 // n_items   # 0 = most popular
flat = faiss.IndexFlatIP(65); flat.add(V)
_, G = flat.search(U, K)
nb = np.bincount(bucket[G].ravel(), minlength=5)
t0 = time.perf_counter()
hnsw = faiss.IndexHNSWFlat(65, 32, faiss.METRIC_INNER_PRODUCT); hnsw.hnsw.efConstruction = 200; hnsw.add(V)
print(f"== HNSW build {time.perf_counter() - t0:.1f}s | exact top-{K} slots per bucket (head->tail): {nb.tolist()}")

def one_by_one(index, Q):
    faiss.omp_set_num_threads(1); t = []
    for q in Q:
        s = time.perf_counter(); index.search(q[None], K); t.append(time.perf_counter() - s)
    faiss.omp_set_num_threads(args.threads)
    return np.array(t) * 1e3

sample = np.random.default_rng(0).choice(n_users, min(5000, n_users), replace=False)
ex_ms = one_by_one(flat, U[sample])
print(f"   exact: p50 {np.median(ex_ms):.3f} ms  p95 {np.percentile(ex_ms, 95):.3f} ms")
print("   ef   recall  p50ms  p95ms  | recall by pop bucket (head->tail)        | tail share  coverage")
ex_tail = (~head[G]).mean(); ex_cov = len(np.unique(G)) / n_items
for ef in [16, 32, 64, 128, 256, 512]:
    hnsw.hnsw.efSearch = ef
    _, A = hnsw.search(U, K)
    hit = (A[:, :, None] == G[:, None, :]).any(1)            # which exact items were found
    rec_b = [hit[bucket[G] == b].mean() if nb[b] else np.nan for b in range(5)]
    ms = one_by_one(hnsw, U[sample])
    print(f"   {ef:3d}  {hit.mean():.4f}  {np.median(ms):.3f}  {np.percentile(ms, 95):.3f}  | "
          + " ".join(f"{r:.3f}" for r in rec_b)
          + f" | {(~head[A]).mean():.4f}  {len(np.unique(A)) / n_items:.4f}")
print(f"   exact                          | {'':39s} | {ex_tail:.4f}  {ex_cov:.4f}")
