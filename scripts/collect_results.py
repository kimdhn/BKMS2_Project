"""Collect E1, E3, E4 (and E5) outputs into results/, grouped by RQ, and record the hardware the runs used.

usage: python scripts/collect_results.py --e1 outputs/<E1 jobid> --e3 outputs/<E3 jobid> [--e5 outputs/<E5 jobid>]
       [--results results]
Each run folder holds one subfolder per category (outputs/<jobid>/<Category>/) and hardware.txt (setup/record_hardware.sh).
E4 output is read from the E3 run: <E3 run>/<Category>/quality_<q>/.
Writes, replacing what was there:
  rq1_page_depth/  page_quality.csv, overlap_by_page_<cat>.png                       (E1)
  rq2_geometry/    summary.csv, build_seconds.csv, cum_overlap_vs_{ef,time}_<cat>.png  (E1)
  rq3_crossover/   summary.csv, build_seconds.csv, picked/crossover/cum_cost/matched.csv,
                   quality_vs_time_<cat>.png, cum_cost_<cat>_q<q>.png                  (E3, E4)
  rq4_strategy/    expected_cost.csv, best_strategy.csv                                (E4)
  rq5_page_ef/     summary.csv, picked.csv, expected_cost.csv, quality_vs_time_<cat>.png (E5, only with --e5)
  sources.csv      E1/E3/E4 (and E5) rows replaced, other rows kept
  hardware.md      the section between the collect_results markers (added at the end if missing)
results/model/ (E0) is not touched. pandas only (no faiss, no torch).
"""
import argparse, os, shutil
import pandas as pd

CATEGORIES = ["Video_Games", "Beauty_and_Personal_Care", "Books"]
SHORT = {"Video_Games": "video_games", "Beauty_and_Personal_Care": "beauty", "Books": "books"}
BEGIN, END = "<!-- collect_results: begin -->", "<!-- collect_results: end -->"

ap = argparse.ArgumentParser()
ap.add_argument("--e1", required=True)
ap.add_argument("--e3", required=True)
ap.add_argument("--e5")
ap.add_argument("--results", default="results")
args = ap.parse_args()
R = args.results


def cats(run):
    found = [c for c in CATEGORIES if os.path.exists(f"{run}/{c}/summary.csv")]
    assert found, f"no category with summary.csv under {run}"
    return found


def short(c):
    return SHORT.get(c, c.lower())


def concat(run, name, **kw):
    """Stack <run>/<cat>/<name> over categories with a leading category column."""
    parts = []
    for c in cats(run):
        df = pd.read_csv(f"{run}/{c}/{name}", **kw)
        df.insert(0, "category", c)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def qualities(run):
    c = cats(run)[0]
    return sorted(d[len("quality_"):] for d in os.listdir(f"{run}/{c}") if d.startswith("quality_") and os.path.isdir(f"{run}/{c}/{d}"))


for d in ["rq1_page_depth", "rq2_geometry", "rq3_crossover", "rq4_strategy"] + (["rq5_page_ef"] if args.e5 else []):
    shutil.rmtree(f"{R}/{d}", ignore_errors=True)
    os.makedirs(f"{R}/{d}")

# ---------- E1: RQ1, RQ2 ----------
e1 = concat(args.e1, "summary.csv")
e1.to_csv(f"{R}/rq2_geometry/summary.csv", index=False)
page = ["category", "geometry", "prefetch", "ef"] + [c for c in e1 if c.startswith(("overlap_p", "score_ratio_p"))]
e1[page + ["cum_overlap_200", "hr_200"]].to_csv(f"{R}/rq1_page_depth/page_quality.csv", index=False)
concat(args.e1, "build_seconds.csv", index_col=0) \
    .to_csv(f"{R}/rq2_geometry/build_seconds.csv", index=True, index_label="index")
for c in cats(args.e1):
    shutil.copy(f"{args.e1}/{c}/overlap_by_page.png", f"{R}/rq1_page_depth/overlap_by_page_{short(c)}.png")
    for f in ["cum_overlap_vs_ef", "cum_overlap_vs_time"]:
        shutil.copy(f"{args.e1}/{c}/{f}.png", f"{R}/rq2_geometry/{f}_{short(c)}.png")

# ---------- E3 + E4: RQ3, RQ4 ----------
concat(args.e3, "summary.csv").to_csv(f"{R}/rq3_crossover/summary.csv", index=False)
concat(args.e3, "build_seconds.csv", index_col=0) \
    .to_csv(f"{R}/rq3_crossover/build_seconds.csv", index=True, index_label="index")
QS = qualities(args.e3)
assert QS, f"no quality_<q>/ under {args.e3}/<Category>/: run E4 first"


def q_concat(name):
    parts = []
    for q in QS:
        df = concat(args.e3, f"quality_{q}/{name}")
        df.insert(1, "quality_target", float(q))
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


for name in ["picked", "crossover", "cum_cost", "matched"]:
    q_concat(f"{name}.csv").to_csv(f"{R}/rq3_crossover/{name}.csv", index=False)
exp = q_concat("expected_cost.csv")
exp.to_csv(f"{R}/rq4_strategy/expected_cost.csv", index=False)
for c in cats(args.e3):
    shutil.copy(f"{args.e3}/{c}/quality_vs_time.png", f"{R}/rq3_crossover/quality_vs_time_{short(c)}.png")
    for q in QS:
        shutil.copy(f"{args.e3}/{c}/quality_{q}/cum_cost.png", f"{R}/rq3_crossover/cum_cost_{short(c)}_q{q}.png")

# cheapest and runner-up per (category, quality, p); no tie rule applied
rows = []
for (c, q), g in exp.groupby(["category", "quality_target"], sort=False):
    s_all = g.set_index("strategy")
    for p in [col for col in g if col.startswith("p")]:
        s = s_all[p].sort_values()
        b1 = s.get("l2_B1")
        rows.append((c, q, float(p[1:]), s.index[0], s.iloc[0], s.index[1], s.iloc[1], s.iloc[1] / s.iloc[0] - 1,
                     b1, None if b1 is None else b1 / s.iloc[0] - 1))
pd.DataFrame(rows, columns=["category", "quality_target", "p", "best", "best_ms", "second", "second_ms", "second_gap",
                            "l2_B1_ms", "l2_B1_gap"]).to_csv(f"{R}/rq4_strategy/best_strategy.csv", index=False)

# ---------- E5: accurate first fetch, cheaper refills ----------
if args.e5:
    for name in ["summary", "picked", "expected_cost"]:
        concat(args.e5, f"{name}.csv").to_csv(f"{R}/rq5_page_ef/{name}.csv", index=False)
    for c in cats(args.e5):
        shutil.copy(f"{args.e5}/{c}/quality_vs_time.png", f"{R}/rq5_page_ef/quality_vs_time_{short(c)}.png")


# ---------- sources.csv and hardware.md ----------
def hardware(run):
    path = f"{run}/hardware.txt"
    if not os.path.exists(path):
        return {}
    return dict(line.split(": ", 1) for line in open(path).read().splitlines() if ": " in line)


runs = {"E1": args.e1, "E3": args.e3} | ({"E5": args.e5} if args.e5 else {})
hw = {e: hardware(r) for e, r in runs.items()}
run_id = {e: os.path.basename(os.path.normpath(r)) for e, r in runs.items()}
new = []
for c in cats(args.e1):
    new.append(("rq1_page_depth/, rq2_geometry/", c, "E1", run_id["E1"], hw["E1"].get("host", "?"),
                f"{args.e1}/{c}/: summary.csv, *.png"))
for c in cats(args.e3):
    new.append(("rq3_crossover/", c, "E3", run_id["E3"], hw["E3"].get("host", "?"),
                f"{args.e3}/{c}/: summary.csv, quality_vs_time.png"))
    new.append(("rq3_crossover/, rq4_strategy/", c, "E4", run_id["E3"], "-",
                f"{args.e3}/{c}/quality_{{{','.join(QS)}}}/"))
for c in cats(args.e5) if args.e5 else []:
    new.append(("rq5_page_ef/", c, "E5", run_id["E5"], hw["E5"].get("host", "?"),
                f"{args.e5}/{c}/: summary.csv, picked.csv, expected_cost.csv, quality_vs_time.png"))
cols = ["results", "category", "experiment", "run", "node", "files"]
old = pd.read_csv(f"{R}/sources.csv") if os.path.exists(f"{R}/sources.csv") else pd.DataFrame(columns=cols)
keep = old[~old.experiment.isin(["E1", "E3", "E4"] + (["E5"] if args.e5 else []))]
pd.concat([keep, pd.DataFrame(new, columns=cols)], ignore_index=True).to_csv(f"{R}/sources.csv", index=False)

KEYS = ["host", "cpu", "sockets", "cores_per_socket", "threads_per_core", "memory_total", "os", "kernel",
        "slurm_cpus_per_task", "slurm_mem_mb", "gpu", "python", "faiss-cpu", "numpy", "pandas", "scipy", "matplotlib",
        "torch"]
lines = [BEGIN, "## Recorded by the runs in `results/` (written by `scripts/collect_results.py`)", "",
         "| Item | " + " | ".join(f"{e} (run {run_id[e]})" for e in runs) + " |", "|---" * (len(runs) + 1) + "|"]
lines += ["| " + " | ".join([k] + [hw[e].get(k, "-") for e in runs]) + " |" for k in KEYS]
lines += ["", "E4 only reads the E3 output (no timing), so its node does not matter.", END]
block = "\n".join(lines)
md = open(f"{R}/hardware.md").read() if os.path.exists(f"{R}/hardware.md") else "# Experiment environment\n"
if BEGIN in md and END in md:
    md = md[:md.index(BEGIN)] + block + md[md.index(END) + len(END):]
else:
    md = md.rstrip("\n") + "\n\n" + block + "\n"
open(f"{R}/hardware.md", "w").write(md)
print(f"collected E1 {args.e1}, E3 {args.e3} (quality {', '.join(QS)})" + (f", E5 {args.e5}" if args.e5 else "")
      + f" into {R}/")
