"""RQ2 Search Geometry: inner-product vs L2-reduced HNSW, efSearch sweep, over 20 pages.

usage: python scripts/exp1_geometry.py [Beauty_and_Personal_Care] [--users 2000] [--out outputs/<jobid>]
Strategies: re-search every page (B=1) and one search + cache (B=20), plus exact every page and exact once + cache.
Writes <out>/{config.yml, sessions.csv.gz, summary.csv, *.png}. Single thread, one query at a time.
"""
import argparse, os, time
import numpy as np
import pandas as pd
from recvec.session import load, l2_reduce, build, run_session, ideal, page_metrics, page_scores, PAGE, PAGES

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Beauty_and_Personal_Care")
ap.add_argument("--users", type=int, default=2000)
ap.add_argument("--out", default=f"outputs/{os.environ.get('SLURM_JOB_ID', 'local')}")
args = ap.parse_args()
out = args.out
os.makedirs(out, exist_ok=True)

D = load(args.category)
U2, V2 = l2_reduce(D.U, D.V)
norm_pct = pd.Series(np.linalg.norm(D.V, axis=1)).rank(pct=True).to_numpy()   # item norm percentile
hist = np.diff(D.X.indptr)
users = np.random.default_rng(0).choice(len(D.U), min(args.users, len(D.U)), replace=False)
truth = {u: ideal(D.V, D.U[u], D.seen(u)) for u in users}

index, build_s = {}, {}
for kind, V in [("flat_ip", D.V), ("hnsw_ip", D.V), ("hnsw_l2", V2)]:
    t = time.perf_counter(); index[kind] = build(V, kind); build_s[kind] = time.perf_counter() - t
print(f"== {args.category}: {len(D.V):,} items, {len(users)} users | build s: "
      + "  ".join(f"{k} {v:.1f}" for k, v in build_s.items()), flush=True)

configs = [("exact", "flat_ip", 1, 0), ("exact", "flat_ip", PAGES, 0)]
for kind in ["hnsw_ip", "hnsw_l2"]:
    configs += [(kind[5:], kind, 1, ef) for ef in [16, 32, 64, 128, 256, 512, 1024]]
    configs += [(kind[5:], kind, PAGES, ef) for ef in [200, 256, 512, 1024]]   # k = 200 needs ef >= 200
with open(f"{out}/config.yml", "w") as f:
    f.write(f"# RQ2 geometry (IP / L2-reduced HNSW) x efSearch on {args.category}, B=1 and B={PAGES}, + exact\n"
            f"category: {args.category}\nusers: {len(users)}  # rng seed 0\nhnsw: {{M: 32, efConstruction: 200}}\n"
            f"configs: {[(g, B, ef) for g, _, B, ef in configs]}\n")

rows = []
for geom, kind, B, ef in configs:
    Q = U2 if geom == "l2" else D.U
    t = time.perf_counter()
    for u in users:
        d, ms, ndis, _ = run_session(index[kind], Q[u], D.seen(u), B, ef)
        over, cum, hr = page_metrics(d, truth[u], D.test_item[u])
        score, score_ideal = page_scores(d, truth[u], D.V, D.U[u])
        for p in range(PAGES):
            page = d[p * PAGE:(p + 1) * PAGE]; page = page[page >= 0]
            rows.append((geom, B, ef, u, hist[u], p + 1, over[p], cum[p], hr[p], score[p], score_ideal[p], ms[p], ndis[p],
                         len(page), norm_pct[page].mean() if len(page) else np.nan))
    print(f"   {geom:5s} B={B:2d} ef={ef:4d}  {time.perf_counter() - t:.0f}s", flush=True)

df = pd.DataFrame(rows, columns=["geometry", "prefetch", "ef", "user", "history", "page", "overlap", "cum_overlap",
                                 "hr", "score", "score_ideal", "ms", "ndis", "n_items", "norm_pct"])
df.to_csv(f"{out}/sessions.csv.gz", index=False)

# per config: overlap at pages 1/5/10/20, cumulative overlap@200, session cost
g = df.groupby(["geometry", "prefetch", "ef"])
pick = lambda p: df[df.page == p].groupby(["geometry", "prefetch", "ef"]).overlap.mean()
summary = pd.DataFrame({f"overlap_p{p}": pick(p) for p in [1, 5, 10, 20]})
for p in [1, 5, 10, 20]:                                  # mean delivered score / mean truth score, over users
    s = df[df.page == p].groupby(["geometry", "prefetch", "ef"])
    summary[f"score_ratio_p{p}"] = s.score.mean() / s.score_ideal.mean()
last = df[df.page == PAGES].groupby(["geometry", "prefetch", "ef"])
summary["cum_overlap_200"] = last.cum_overlap.mean()
summary["hr_200"] = last.hr.mean()
sess = df.groupby(["geometry", "prefetch", "ef", "user"]).agg(ms=("ms", "sum"), ndis=("ndis", "sum"))
summary["session_ms_p50"] = sess.ms.groupby(level=[0, 1, 2]).median()
summary["session_ms_p95"] = sess.ms.groupby(level=[0, 1, 2]).quantile(0.95)
summary["session_ndis"] = sess.ndis.groupby(level=[0, 1, 2]).mean()
summary["underfill_pages"] = g.n_items.apply(lambda s: (s < PAGE).mean())
summary["norm_pct_delivered"] = g.norm_pct.mean()
summary = summary.reset_index()
summary.to_csv(f"{out}/summary.csv", index=False)
pd.set_option("display.width", 220)
print(summary.round(3).to_string(index=False))
pd.Series(build_s).to_csv(f"{out}/build_seconds.csv", header=["seconds"])

# ---------- figures ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"ip": "#2a78d6", "l2": "#eb6834", "exact": "#888780"}
NAME = {"ip": "HNSW inner product", "l2": "HNSW L2-reduced", "exact": "exact"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e3", "grid.linewidth": 0.6})

# 1. per-page overlap, re-search every page, by efSearch
efs = [64, 256, 1024]
fig, axes = plt.subplots(1, len(efs), figsize=(11, 3.4), sharey=True)
for ax, ef in zip(axes, efs):
    for geom in ["ip", "l2"]:
        s = df[(df.geometry == geom) & (df.prefetch == 1) & (df.ef == ef)].groupby("page").overlap.mean()
        ax.plot(s.index, s.values, color=COL[geom], lw=2, marker="o", ms=4, label=NAME[geom])
    ax.set_title(f"efSearch = {ef}"); ax.set_xlabel("page"); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("overlap@10 with exact")
axes[0].legend(frameon=False, loc="lower left")
fig.suptitle(f"{args.category}: re-search every page", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{out}/overlap_by_page.png", dpi=200); plt.close(fig)

# 2. quality vs search effort: cumulative overlap@200 vs efSearch / vs session ndis
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, B, title in [(axes[0], 1, "re-search every page"), (axes[1], PAGES, "one search + cache")]:
    for geom in ["ip", "l2"]:
        s = summary[(summary.geometry == geom) & (summary.prefetch == B)]
        ax.plot(s.ef, s.cum_overlap_200, color=COL[geom], lw=2, marker="o", ms=5, label=NAME[geom])
    ax.set_xscale("log", base=2); ax.set_xlabel("efSearch"); ax.set_title(title); ax.set_ylim(0, 1.03)
axes[0].set_ylabel("cumulative overlap@200")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(f"{out}/cum_overlap_vs_ef.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.8))
for geom in ["ip", "l2"]:
    for B, ls in [(1, "-"), (PAGES, "--")]:
        s = summary[(summary.geometry == geom) & (summary.prefetch == B)]
        ax.plot(s.session_ms_p50, s.cum_overlap_200, color=COL[geom], lw=2, ls=ls, marker="o", ms=5,
                label=f"{NAME[geom]}, {'re-search' if B == 1 else 'cache'}")
ex = summary[(summary.geometry == "exact") & (summary.prefetch == PAGES)].iloc[0]
ax.scatter([ex.session_ms_p50], [ex.cum_overlap_200], color=COL["exact"], s=60, zorder=3, label="exact once + cache")
ax.set_xscale("log"); ax.set_xlabel("session time, 20 pages (ms, p50, single thread)")
ax.set_ylabel("cumulative overlap@200"); ax.set_ylim(0, 1.03)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{out}/cum_overlap_vs_time.png", dpi=200); plt.close(fig)
print("saved", out)
