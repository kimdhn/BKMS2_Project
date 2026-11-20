"""Pilot for proposal.md (Retailrocket, exclusion policy by event type and time).

usage: python scripts/pilot_rr.py [--test-days 14 | --per-user [--gap-hours 0]]
Checks whether the proposal's evaluation is feasible before any model is trained:
  1. event / user / item statistics
  2. temporal split: how many evaluation users (buyers after the cutoff with history before it)
  3. is the future purchase already in the user's past interactions?  (-> removed by which policy)
  4. size of the exclusion list per policy
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--test-days", type=int, default=14)
ap.add_argument("--per-user", action="store_true", help="cut each buyer just before their last purchase")
ap.add_argument("--gap-hours", type=float, default=0, help="per-user: drop history newer than this before the cut")
args = ap.parse_args()

ev = pd.read_csv("data/raw/retailrocket/events.csv")
ev["t"] = pd.to_datetime(ev.timestamp, unit="ms")
print(f"== events {len(ev):,}  visitors {ev.visitorid.nunique():,}  items {ev.itemid.nunique():,}  "
      f"{ev.t.min():%Y-%m-%d} .. {ev.t.max():%Y-%m-%d}")
print("   " + "  ".join(f"{k} {v:,}" for k, v in ev.event.value_counts().items()))
per_v = ev.groupby("visitorid").size()
print(f"   events per visitor: median {per_v.median():.0f}, share with 1 event {(per_v == 1).mean():.1%}, "
      f">=5 events {(per_v >= 5).mean():.1%}")
buyers = ev[ev.event == "transaction"].visitorid.nunique()
print(f"   visitors with >=1 transaction: {buyers:,}")

if args.per_user:
    # each buyer's last purchase is the label; history = that user's events before (cut - gap)
    last = (ev[ev.event == "transaction"].sort_values("t").drop_duplicates("visitorid", keep="last")
            [["visitorid", "itemid", "t"]].rename(columns={"t": "cut"}))
    e = ev.merge(last[["visitorid", "cut"]], on="visitorid", how="left")
    past = e[e.cut.isna() | (e.t < e.cut - pd.Timedelta(hours=args.gap_hours))]   # non-buyers: all events
    hist_users = set(past[past.cut.notna()].visitorid)
    evalset = last[last.visitorid.isin(hist_users)][["visitorid", "itemid"]]
    print(f"== split: per user, label = last purchase, history gap {args.gap_hours} h")
    first_buy = last
else:
    # global cutoff, as in the proposal: past -> model + exclusion, future purchase -> label
    cut = ev.t.max() - pd.Timedelta(days=args.test_days)
    past, fut = ev[ev.t < cut], ev[ev.t >= cut]
    first_buy = (fut[fut.event == "transaction"].sort_values("t")
                 .drop_duplicates("visitorid")[["visitorid", "itemid"]])
    evalset = first_buy[first_buy.visitorid.isin(set(past.visitorid))]
    print(f"== split: cutoff {cut:%Y-%m-%d} (last {args.test_days} days) | past events {len(past):,}")
train_items = set(past.itemid)
print(f"   buyers in label period {len(first_buy):,}; with history (= eval users) {len(evalset):,}; "
      f"label item unseen in past catalog {(~evalset.itemid.isin(train_items)).mean():.1%}")

# ---- is the label already in the user's past?  by strongest past event type
rank = {"view": 1, "addtocart": 2, "transaction": 3}
strongest = (past.assign(r=past.event.map(rank)).groupby(["visitorid", "itemid"]).r.max())
lab = evalset.set_index(["visitorid", "itemid"]).index
r = strongest.reindex(lab).fillna(0).to_numpy()
print("== label item in user's past (strongest event):  "
      f"none {(r == 0).mean():.1%}  view {(r == 1).mean():.1%}  cart {(r == 2).mean():.1%}  "
      f"bought {(r == 3).mean():.1%}")
print("   -> label removed by policy:  exclude-all " f"{(r >= 1).mean():.1%} | exclude-cart+bought "
      f"{(r >= 2).mean():.1%} | exclude-bought {(r == 3).mean():.1%} | none 0%")

# ---- exclusion list sizes per policy (eval users)
pe = past[past.visitorid.isin(set(evalset.visitorid))]
for name, m in [("exclude-all", pe.event.notna()), ("exclude-cart+bought", pe.event != "view"),
                ("exclude-bought", pe.event == "transaction")]:
    s = pe[m].groupby("visitorid").itemid.nunique().reindex(evalset.visitorid).fillna(0)
    print(f"   |excluded(u)| {name:20s} median {s.median():.0f}  p95 {s.quantile(.95):.0f}  "
          f"max {s.max():.0f}  zero {(s == 0).mean():.1%}")
