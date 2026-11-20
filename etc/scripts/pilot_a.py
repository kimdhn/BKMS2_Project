"""Pilot for Proposal A: is seen(u) concentrated at the top of the user's ranking?

usage: python scripts/pilot_a.py [Video_Games] [--emb data/embeddings/Video_Games_bpr64_s42_e20]
Needs embeddings from pilot_check.py (same id mapping: train+valid, order of first appearance).
"""
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Video_Games")
ap.add_argument("--data-dir", default="data/5core")
ap.add_argument("--emb", default=None)
args = ap.parse_args()
emb = args.emb or f"data/embeddings/{args.category}_bpr64_s42_e20"
K = 10

d = {s: pd.read_json(f"{args.data_dir}/{args.category}.{s}.jsonl", lines=True) for s in ["train", "valid"]}
fit = pd.concat([d["train"], d["valid"]])
user_ids = pd.Index(fit.user_id.unique()); item_ids = pd.Index(fit.parent_asin.unique())
fu, fi = user_ids.get_indexer(fit.user_id), item_ids.get_indexer(fit.parent_asin)
n_users, n_items = len(user_ids), len(item_ids)
X = sp.csr_matrix((np.ones(len(fu), bool), (fu, fi)), shape=(n_users, n_items))
U, V = np.load(emb + "_U.npy"), np.load(emb + "_V.npy")
hist = np.diff(X.indptr); pop = np.asarray(X.sum(0)).ravel()
max_seen = hist.max()

# popularity-matched random set: each seen item -> random item from the same popularity decile
# ponytail: may hit an item the user has seen (prob ~|seen|/bucket size), negligible here
order = np.lexsort((np.arange(n_items), pop)); bucket = np.empty(n_items, int)
bucket[order] = np.arange(n_items) * 10 // n_items
members = [order[np.arange(n_items)[np.arange(n_items) * 10 // n_items == b]] for b in range(10)]
rng = np.random.default_rng(0)
R = X.copy(); R.indices = np.array([rng.choice(members[bucket[i]]) for i in X.indices]); R.sort_indices()

groups = [(1, 3), (4, 5), (6, 10), (11, 25), (26, 50), (51, 10**9)]
C_real, C_rand, depth = np.empty(n_users), np.empty(n_users), np.empty(n_users, int)
T = K + max_seen
BS = max(64, 50_000_000 // n_items)                                   # ~200 MB score block
for s in range(0, n_users, BS):
    uu = np.arange(s, min(s + BS, n_users))
    sc = U[uu] @ V.T
    top = np.argpartition(-sc, T, axis=1)[:, :T]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sc, top, 1), 1), 1)   # exact unfiltered ranking
    seen_top = np.take_along_axis(X[uu].toarray(), top, 1)
    rand_top = np.take_along_axis(R[uu].toarray(), top, 1)
    m = np.minimum(hist[uu], K)
    C_real[uu] = seen_top[:, :K].sum(1) / m
    C_rand[uu] = rand_top[:, :K].sum(1) / m
    depth[uu] = np.argmax(np.cumsum(~seen_top, 1) == K, 1) + 1          # rank of k-th unseen item = d(u)

print(f"== {args.category}: users {n_users:,} items {n_items:,} | |seen(u)| = train+valid: "
      f"min {hist.min()}, median {np.median(hist):.0f}, p95 {np.percentile(hist, 95):.0f}, "
      f"p99 {np.percentile(hist, 99):.0f}, max {max_seen}")
print(f"   C@{K}: real {C_real.mean():.4f}  matched random {C_rand.mean():.4f}  "
      f"-> correlation position {(C_real.mean() - C_rand.mean()) / (1 - C_rand.mean()):.3f}")
print(f"   group     users   C@10 real  C@10 rand | d(u)-k: mean  p95  max | |seen|  k+max_seen waste (x d(u))")
for lo, hi in groups:
    g = (hist >= lo) & (hist <= hi)
    if not g.any(): continue
    e = depth[g] - K
    print(f"   {lo:>2}-{'' if hi > 10**8 else hi:<4} {g.sum():>8,}   {C_real[g].mean():.4f}     {C_rand[g].mean():.4f}  |"
          f"  {e.mean():6.2f} {np.percentile(e, 95):4.0f} {e.max():4d} | {hist[g].mean():6.1f}  "
          f"{np.mean(T / depth[g]):8.1f}")
