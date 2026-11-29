"""E3 (RQ3): prefetch size B x efSearch on L2-reduced HNSW, plus exact, over 20 pages.

usage: python scripts/rq3_prefetch.py [Beauty_and_Personal_Care] [--users 2000] [--out outputs/<jobid>]
B pages are fetched whenever the buffer is empty (k = 10B). efSearch grid per B: {10B} + GRID values above 10B.
Writes <out>/{config.yml, sessions.csv.gz, summary.csv, build_seconds.csv, quality_vs_time.png}.
Same users, truth, timing and session runner as E1 (rq2_geometry.py). Single thread, one query at a time.
Cost at matched quality: python scripts/cost_at_quality.py <out> --quality <q>
"""
import argparse, os, time
import numpy as np
import pandas as pd
from recvec.session import load, l2_reduce, build, run_session, ideal, page_metrics, page_scores, PAGE, PAGES

BS = [1, 2, 4, 5, 10, 20]
GRID = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Beauty_and_Personal_Care")
ap.add_argument("--users", type=int, default=2000)
ap.add_argument("--out", default=f"outputs/{os.environ.get('SLURM_JOB_ID', 'local')}")
args = ap.parse_args()
out = args.out
os.makedirs(out, exist_ok=True)

D = load(args.category)
U2, V2 = l2_reduce(D.U, D.V)
hist = np.diff(D.X.indptr)
users = np.random.default_rng(0).choice(len(D.U), min(args.users, len(D.U)), replace=False)
truth = {u: ideal(D.V, D.U[u], D.seen(u)) for u in users}

index, build_s = {}, {}
for kind, V in [("flat_ip", D.V), ("hnsw_l2", V2)]:
    t = time.perf_counter(); index[kind] = build(V, kind); build_s[kind] = time.perf_counter() - t
print(f"== {args.category}: {len(D.V):,} items, {len(users)} users | build s: "
      + "  ".join(f"{k} {v:.1f}" for k, v in build_s.items()), flush=True)

configs = [("exact", "flat_ip", B, 0) for B in BS]
for B in BS:
    configs += [("l2", "hnsw_l2", B, ef) for ef in [PAGE * B] + [g for g in GRID if g > PAGE * B]]
with open(f"{out}/config.yml", "w") as f:
    f.write(f"# E3 prefetch size B x efSearch (L2-reduced HNSW) + exact on {args.category}, {PAGES} pages\n"
            f"category: {args.category}\nusers: {len(users)}  # rng seed 0\nhnsw: {{M: 32, efConstruction: 200}}\n"
            f"prefetch: {BS}\nef_grid: {GRID}  # per B: 10B and values above 10B\n"
            f"configs: {[(g, B, ef) for g, _, B, ef in configs]}\n")

rows = []
for geom, kind, B, ef in configs:
    Q = U2 if geom == "l2" else D.U
    t = time.perf_counter()
    for u in users:
        d, ms, ndis, peak = run_session(index[kind], Q[u], D.seen(u), B, ef)
        over, cum, hr = page_metrics(d, truth[u], D.test_item[u])
        score, score_ideal = page_scores(d, truth[u], D.V, D.U[u])
        for p in range(PAGES):
            n = int((d[p * PAGE:(p + 1) * PAGE] >= 0).sum())
            rows.append((geom, B, ef, u, hist[u], p + 1, over[p], cum[p], hr[p], score[p], score_ideal[p], ms[p], ndis[p],
                         n, peak))
    print(f"   {geom:5s} B={B:2d} ef={ef:4d}  {time.perf_counter() - t:.0f}s", flush=True)

key = ["geometry", "prefetch", "ef"]
df = pd.DataFrame(rows, columns=key + ["user", "history", "page", "overlap", "cum_overlap", "hr", "score", "score_ideal",
                                       "ms", "ndis", "n_items", "peak"])
df.to_csv(f"{out}/sessions.csv.gz", index=False)

# per config: quality at page 20, first-page and session cost, session memory
last = df[df.page == PAGES].groupby(key)
summary = pd.DataFrame({"cum_overlap_200": last.cum_overlap.mean(), "hr_200": last.hr.mean(),
                        "score_ratio_p20": last.score.mean() / last.score_ideal.mean()})
summary["first_page_ms"] = df[df.page == 1].groupby(key).ms.mean()
sess = df.groupby(key + ["user"]).agg(ms=("ms", "sum"), ndis=("ndis", "sum"), peak=("peak", "first"))
lv = [0, 1, 2]
summary["session_ms_mean"] = sess.ms.groupby(level=lv).mean()
summary["session_ms_p50"] = sess.ms.groupby(level=lv).median()
summary["session_ms_p95"] = sess.ms.groupby(level=lv).quantile(0.95)
summary["session_ndis"] = sess.ndis.groupby(level=lv).mean()
summary["peak_items"] = sess.peak.groupby(level=lv).max()
summary["underfill_pages"] = df.groupby(key).n_items.apply(lambda s: (s < PAGE).mean())
summary = summary.reset_index()
summary.to_csv(f"{out}/summary.csv", index=False)
pd.set_option("display.width", 220)
print(summary.round(3).to_string(index=False))
pd.Series(build_s).to_csv(f"{out}/build_seconds.csv", header=["seconds"])

# ---------- figure: quality vs session time, one line per B (L2), exact as points ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e3", "grid.linewidth": 0.6})
cmap = plt.get_cmap("viridis")
fig, ax = plt.subplots(figsize=(6.5, 4))
for c, B in enumerate(BS):
    col = cmap(c / (len(BS) - 1))
    s = summary[(summary.geometry == "l2") & (summary.prefetch == B)]
    ax.plot(s.session_ms_mean, s.cum_overlap_200, color=col, lw=2, marker="o", ms=4, label=f"L2 HNSW, B={B}")
    e = summary[(summary.geometry == "exact") & (summary.prefetch == B)]
    ax.scatter(e.session_ms_mean, e.cum_overlap_200, color=col, marker="s", s=40, zorder=3)
ax.set_xscale("log"); ax.set_xlabel("session time, 20 pages (ms, mean, single thread)")
ax.set_ylabel("cumulative overlap@200"); ax.set_title(f"{args.category}: squares = exact")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{out}/quality_vs_time.png", dpi=200); plt.close(fig)
print("saved", out)
