"""E5: keep the first fetch accurate, search cheaper on refills (HNSW, L2-reduced and inner product, 20 pages).

usage: python scripts/exp5_page_ef.py [Beauty_and_Personal_Care] --e3 outputs/<E3 jobid>/<Category> [--quality 0.99]
       [--users 2000] [--out outputs/<jobid>/<Category>]
Per geometry and B in {1, 2, 4, 5, 10}, the first fetch (pages 1..B) uses ef1:
  l2  the efSearch E4 picked at --quality for L2 B (<e3>/quality_<q>/picked.csv)
  ip  IP_EF1 = 1024 (IP reaches no quality target; 1024 is the E1 setting behind the RQ1 observation)
Refills use ef_later in {10B} + GRID values between 10B and ef1, + ef1 (= unchanged config, the baseline).
B=20 has no refill and is left out. Same users, truth, timing and session runner as E1/E3.
Quality: HR@200 and score ratio over 20 pages (cumulative overlap@200 is reported, not used to judge).
Each config vs the baseline of the same (geometry, B), paired over users: HR difference and relative score-ratio
change with bootstrap 95% CI. A config passes if the CI lower bounds are >= -HR_TOL and >= -SCORE_TOL;
per (geometry, B) the cheapest passing one is picked.
Writes <out>/{config.yml, sessions.csv.gz, summary.csv, picked.csv, expected_cost.csv, build_seconds.csv,
quality_vs_time.png}.
"""
import argparse, os, time
import numpy as np
import pandas as pd
from recvec.session import load, l2_reduce, build, run_session, ideal, page_metrics, page_scores, PAGE, PAGES

BS = [1, 2, 4, 5, 10]
GRID = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]  # same as E3
IP_EF1 = 1024
PS = [round(0.05 * i, 2) for i in range(1, 20)]  # same as E4
HR_TOL, SCORE_TOL = 0.005, 0.01                   # provisional: HR -0.5%p, score ratio -1%
N_BOOT = 1000

ap = argparse.ArgumentParser()
ap.add_argument("category", nargs="?", default="Beauty_and_Personal_Care")
ap.add_argument("--e3", required=True)
ap.add_argument("--quality", type=float, default=0.99)
ap.add_argument("--users", type=int, default=2000)
ap.add_argument("--out", default=f"outputs/{os.environ.get('SLURM_JOB_ID', 'local')}")
args = ap.parse_args()
out = args.out
os.makedirs(out, exist_ok=True)

picked_e4 = pd.read_csv(f"{args.e3}/quality_{args.quality}/picked.csv")
ef1_l2 = {B: int(ef) for g, B, ef in picked_e4[["geometry", "prefetch", "ef"]].itertuples(index=False) if g == "l2"}

D = load(args.category)
U2, V2 = l2_reduce(D.U, D.V)
hist = np.diff(D.X.indptr)
users = np.random.default_rng(0).choice(len(D.U), min(args.users, len(D.U)), replace=False)
truth = {u: ideal(D.V, D.U[u], D.seen(u)) for u in users}

index, build_s = {}, {}
for geom, kind, V in [("l2", "hnsw_l2", V2), ("ip", "hnsw_ip", D.V)]:
    t = time.perf_counter(); index[geom] = build(V, kind); build_s[kind] = time.perf_counter() - t
query = {"l2": U2, "ip": D.U}
print(f"== {args.category}: {len(D.V):,} items, {len(users)} users | build s: "
      + "  ".join(f"{k} {v:.1f}" for k, v in build_s.items()), flush=True)

configs = []
for geom in ["l2", "ip"]:
    for B in BS:
        ef1 = IP_EF1 if geom == "ip" else ef1_l2.get(B)
        if ef1 is None:
            print(f"   l2 B={B}: no ef reaches quality {args.quality} in {args.e3}, skipped", flush=True)
            continue
        configs += [(geom, B, ef1, e) for e in sorted({PAGE * B, ef1} | {g for g in GRID if PAGE * B < g < ef1})]
with open(f"{out}/config.yml", "w") as f:
    f.write(f"# E5 accurate first fetch (ef1), cheaper refills (ef_later), L2-reduced and IP HNSW, "
            f"{args.category}, {PAGES} pages\n"
            f"category: {args.category}\nusers: {len(users)}  # rng seed 0, same as E1/E3\n"
            f"hnsw: {{M: 32, efConstruction: 200}}\nprefetch: {BS}\n"
            f"ef1_l2: {ef1_l2}  # from {args.e3}/quality_{args.quality}/picked.csv\nef1_ip: {IP_EF1}\n"
            f"ef_later_grid: {GRID}  # per B: 10B, values between 10B and ef1, ef1\n"
            f"tolerance: {{hr: {HR_TOL}, score_ratio: {SCORE_TOL}}}  # provisional\nbootstrap: {N_BOOT}  # rng seed 0\n"
            f"configs: {configs}\n")

rows = []
for geom, B, ef1, ef_later in configs:
    t = time.perf_counter()
    for u in users:
        d, ms, ndis, peak = run_session(index[geom], query[geom][u], D.seen(u), B, ef1, ef_later=ef_later)
        over, cum, hr = page_metrics(d, truth[u], D.test_item[u])
        score, score_ideal = page_scores(d, truth[u], D.V, D.U[u])
        for p in range(PAGES):
            n = int((d[p * PAGE:(p + 1) * PAGE] >= 0).sum())
            rows.append((geom, B, ef1, ef_later, u, hist[u], p + 1, over[p], cum[p], hr[p], score[p], score_ideal[p],
                         ms[p], ndis[p], n, peak))
    print(f"   {geom} B={B:2d} ef1={ef1:4d} ef_later={ef_later:4d}  {time.perf_counter() - t:.0f}s", flush=True)

key = ["geometry", "prefetch", "ef1", "ef_later"]
df = pd.DataFrame(rows, columns=key + ["user", "history", "page", "overlap", "cum_overlap", "hr", "score", "score_ideal",
                                       "ms", "ndis", "n_items", "peak"])
df.to_csv(f"{out}/sessions.csv.gz", index=False)
pd.Series(build_s).to_csv(f"{out}/build_seconds.csv", header=["seconds"])

# ---------- per user: HR@200, score over 20 pages, session cost ----------
per_user = df.groupby(key + ["user"]).agg(hr=("hr", "last"), score=("score", "sum"),   # sum skips nan (empty page)
                                          score_ideal=("score_ideal", "sum"), ms=("ms", "sum"), ndis=("ndis", "sum"))
last = df[df.page == PAGES].groupby(key)
summary = pd.DataFrame({"cum_overlap_200": last.cum_overlap.mean(), "hr_200": last.hr.mean()})
g = per_user.groupby(level=list(range(len(key))))
summary["score_ratio"] = g.score.sum() / g.score_ideal.sum()
summary["first_fetch_overlap"] = df[df.page <= df.prefetch].groupby(key).overlap.mean()
summary["session_ms_mean"] = g.ms.mean()
summary["session_ms_p50"] = g.ms.median()
summary["session_ndis"] = g.ndis.mean()

# ---------- paired vs baseline (ef_later = ef1) of the same (geometry, B), bootstrap over users ----------
idx = np.random.default_rng(0).integers(0, len(users), (N_BOOT, len(users)))
stats = {}
for geom, B, ef1, ef_later in configs:
    c, b = per_user.loc[(geom, B, ef1, ef_later)], per_user.loc[(geom, B, ef1, ef1)]   # both indexed by user, same order
    d_hr = (c.hr.values - b.hr.values).astype(float)
    sc, ic, sb, ib = (x.values for x in (c.score, c.score_ideal, b.score, b.score_ideal))
    hr_boot = d_hr[idx].mean(1)
    sc_boot = (sc[idx].sum(1) / ic[idx].sum(1)) / (sb[idx].sum(1) / ib[idx].sum(1)) - 1
    stats[(geom, B, ef1, ef_later)] = [d_hr.mean(), *np.percentile(hr_boot, [2.5, 97.5]),
                                       (sc.sum() / ic.sum()) / (sb.sum() / ib.sum()) - 1,
                                       *np.percentile(sc_boot, [2.5, 97.5])]
summary = summary.join(pd.DataFrame(list(stats.values()), index=pd.MultiIndex.from_tuples(stats, names=key), columns=[
    "hr_diff", "hr_diff_lo", "hr_diff_hi", "score_change", "score_change_lo", "score_change_hi"]))
summary["passes"] = (summary.hr_diff_lo >= -HR_TOL) & (summary.score_change_lo >= -SCORE_TOL)
summary = summary.reset_index()
gb = ["geometry", "prefetch"]
base_ms = summary[summary.ef_later == summary.ef1].set_index(gb).session_ms_mean
summary["saving"] = 1 - summary.session_ms_mean / base_ms.reindex(pd.MultiIndex.from_frame(summary[gb])).values
summary.to_csv(f"{out}/summary.csv", index=False)
pd.set_option("display.width", 240)
print(summary.round(4).to_string(index=False))

# ---------- expected cost sum_r p^(r-1) ms_r (as E4), and the pick per (geometry, B) ----------
ms = df.groupby(key + ["page"]).ms.mean().unstack(key)
exp = pd.DataFrame({f"p{p}": ms.mul(p ** (ms.index - 1), axis=0).sum() for p in PS}).reset_index()
exp.to_csv(f"{out}/expected_cost.csv", index=False)
base = summary[summary.ef_later == summary.ef1].assign(role="baseline")
best = summary[summary.passes].sort_values("session_ms_mean").groupby(gb).head(1).assign(role="picked")
picked = pd.concat([base, best]).sort_values(gb + ["role"]).merge(exp, on=key)
picked.to_csv(f"{out}/picked.csv", index=False)
print(picked[["role"] + key + ["hr_200", "score_ratio", "session_ms_mean", "saving", "p0.5", "p0.9"]].round(4)
      .to_string(index=False))

# ---------- figure: HR@200 and score ratio vs session time, one line per (geometry, B) ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e3", "grid.linewidth": 0.6})
cmap = plt.get_cmap("viridis")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col, label in [(axes[0], "hr_200", "HR@200"), (axes[1], "score_ratio", "score ratio, 20 pages")]:
    for geom, ls in [("l2", "-"), ("ip", "--")]:
        for c, B in enumerate(BS):
            s = summary[(summary.geometry == geom) & (summary.prefetch == B)].sort_values("ef_later")
            if s.empty:
                continue
            color = cmap(c / (len(BS) - 1))
            ax.plot(s.session_ms_mean, s[col], color=color, lw=2, ls=ls, marker="o", ms=4, label=f"{geom.upper()} B={B}")
            b = s[s.ef_later == s.ef1]
            ax.scatter(b.session_ms_mean, b[col], color="white", edgecolor=color, marker="s", s=50, zorder=3)
    ax.set_xscale("log"); ax.set_xlabel("session time, 20 pages (ms, mean, single thread)"); ax.set_ylabel(label)
axes[0].legend(frameon=False, fontsize=7, ncol=2)
fig.suptitle(f"{args.category}: refill efSearch lowered; solid L2, dashed IP; squares = baseline (ef1 on every fetch)")
fig.tight_layout(); fig.savefig(f"{out}/quality_vs_time.png", dpi=200); plt.close(fig)
print("saved", out)
