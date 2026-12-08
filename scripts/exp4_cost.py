"""RQ3/RQ4 (preliminary) from an E1 run: cost of each strategy at matched quality.

usage: python scripts/exp4_cost.py outputs/<E1 or E3 run> [--quality 0.9]
Quality = mean cumulative overlap@200 (page 20). For each ANN (geometry, B), pick the smallest efSearch that reaches
--quality; exact strategies always qualify. From the per-page ms of the picked configs:
  cum_cost.csv       mean ms per page and cumulative ms (RQ3)
  crossover.csv      first page where a cache strategy is no more expensive than re-search so far (RQ3)
  expected_cost.csv  sum_r p^(r-1) * ms_r for p in 0.05..0.95 step 0.05 (RQ4)
  matched.csv        each cache strategy vs B=1 of the same geometry at the smallest ef reaching the cache's own quality
  cum_cost.png       cumulative ms by page of the picked strategies
picked.csv gets session memory (peak buffered items, bytes as int64 ids) when the run has a `peak` column (E3).
Writes <run>/quality_<q>/. pandas only (no faiss, no torch).
"""
import argparse, os
import numpy as np
import pandas as pd

PS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05, 0.10, ..., 0.95
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--quality", type=float, default=0.9)
args = ap.parse_args()
out = f"{args.run}/quality_{args.quality}"
os.makedirs(out, exist_ok=True)

df = pd.read_csv(f"{args.run}/sessions.csv.gz")
pages = df.page.max()
key = ["geometry", "prefetch", "ef"]
quality = df[df.page == pages].groupby(key).cum_overlap.mean().rename("quality").reset_index()

# ---------- pick: smallest ef reaching the quality, per (geometry, B) ----------
ok = quality[(quality.geometry == "exact") | (quality.quality >= args.quality)]
picked = ok.sort_values("ef").groupby(["geometry", "prefetch"]).head(1).sort_values(["geometry", "prefetch"])
missing = quality[~quality.set_index(["geometry", "prefetch"]).index.isin(picked.set_index(["geometry", "prefetch"]).index)]
for g, B in missing[["geometry", "prefetch"]].drop_duplicates().itertuples(index=False):
    print(f"   {g} B={B}: no efSearch reaches quality {args.quality}")
picked["strategy"] = [f"{g}_B{B}" for g, B in zip(picked.geometry, picked.prefetch)]
if "peak" in df:                                   # session memory: max buffered-but-not-shown items, ids as int64
    peak = df[df.page == 1].groupby(key).peak.max().rename("peak_items")
    picked = picked.merge(peak.reset_index(), on=key)
    picked["peak_bytes"] = picked.peak_items * 8
picked.to_csv(f"{out}/picked.csv", index=False)
print(picked.to_string(index=False))

# ---------- RQ3: cumulative cost per page ----------
per_page = df.groupby(key + ["page"]).agg(ms=("ms", "mean"), ndis=("ndis", "mean")).reset_index()
cost = per_page.merge(picked[key + ["strategy"]], on=key).drop(columns=key)[["strategy", "page", "ms", "ndis"]]
cost["cum_ms"] = cost.groupby("strategy").ms.cumsum()
cost.to_csv(f"{out}/cum_cost.csv", index=False)

cum = cost.pivot(index="page", columns="strategy", values="cum_ms")
rows = []
for base in [s for s in cum if s.endswith("_B1")]:
    for other in [s for s in cum if s != base and not s.endswith("_B1")]:
        cheaper = cum.index[cum[other] <= cum[base]]
        rows.append((base, other, cheaper.min() if len(cheaper) else np.nan))
cross = pd.DataFrame(rows, columns=["re_search", "cache", "crossover_page"])
cross.to_csv(f"{out}/crossover.csv", index=False)
print(cross.to_string(index=False))

# ---------- RQ4: expected session cost under page-continuation probability p ----------
ms = cost.pivot(index="page", columns="strategy", values="ms")
exp = pd.DataFrame({f"p{p}": (ms.mul(p ** (ms.index - 1), axis=0)).sum() for p in PS})
exp.index.name = "strategy"
exp.to_csv(f"{out}/expected_cost.csv")
print(exp.round(3).to_string())
print("best:", {c: exp[c].idxmin() for c in exp})

# ---------- matched quality (supplementary): B=1 ef raised to each cache strategy's own quality ----------
rows = []
for r in picked[picked.prefetch > 1].itertuples(index=False):
    cand = quality[(quality.geometry == r.geometry) & (quality.prefetch == 1) & (quality.quality >= r.quality)]
    if not len(cand):
        rows.append((r.strategy, r.ef, r.quality, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
    b1 = cand.sort_values("ef").iloc[0]
    c = per_page[(per_page.geometry == r.geometry) & (per_page.prefetch == 1) & (per_page.ef == b1.ef)].set_index("page").ms.cumsum()
    o = cost[cost.strategy == r.strategy].set_index("page").cum_ms
    cheaper = o.index[o <= c]
    rows.append((r.strategy, r.ef, r.quality, b1.ef, b1.quality, cheaper.min() if len(cheaper) else np.nan,
                 c.iloc[-1], o.iloc[-1]))
matched = pd.DataFrame(rows, columns=["cache", "cache_ef", "cache_quality", "re_search_ef", "re_search_quality",
                                      "crossover_page", "re_search_cum_ms", "cache_cum_ms"])
matched.to_csv(f"{out}/matched.csv", index=False)
print(matched.round(4).to_string(index=False))

# ---------- figure: cumulative ms by page ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e3", "grid.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(6.5, 4))
for name, g in cost.groupby("strategy"):
    ax.plot(g.page, g.cum_ms, lw=2, marker="o", ms=3, ls="--" if name.startswith("exact") else "-", label=name)
ax.set_yscale("log"); ax.set_xlabel("page"); ax.set_xticks([1, 5, 10, 15, 20])
ax.set_ylabel("cumulative ms (mean, single thread)"); ax.set_title(f"quality >= {args.quality}")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(f"{out}/cum_cost.png", dpi=200); plt.close(fig)
print("saved", out)
