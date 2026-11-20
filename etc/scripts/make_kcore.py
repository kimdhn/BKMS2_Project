"""Build a k-core leave-last-out split from raw Amazon 2023 reviews (as in the tutorial notebook).

usage: python scripts/make_kcore.py data/raw/amazon2023/All_Beauty.jsonl.gz All_Beauty_2core --k 2
Writes data/kcore/<name>.{train,valid,test}.jsonl  (valid is empty; last review per user = test).
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("name"); ap.add_argument("--k", type=int, default=2)
args = ap.parse_args()

df = pd.concat(c[["user_id", "parent_asin", "timestamp"]]
               for c in pd.read_json(args.raw, lines=True, chunksize=500_000))
df = df.sort_values("timestamp").drop_duplicates(["user_id", "parent_asin"])     # first review only
while True:                                                                       # k-core, as in the tutorial
    kept = df[df.user_id.map(df.user_id.value_counts()).ge(args.k)
              & df.parent_asin.map(df.parent_asin.value_counts()).ge(args.k)]
    if len(kept) == len(df): break
    df = kept
last = df.groupby("user_id").cumcount(ascending=False) == 0
os.makedirs("data/kcore", exist_ok=True)
for split, part in [("train", df[~last]), ("valid", df.iloc[:0]), ("test", df[last])]:
    part[["user_id", "parent_asin"]].to_json(f"data/kcore/{args.name}.{split}.jsonl", orient="records", lines=True)
print(f"{args.name}: users {df.user_id.nunique():,} items {df.parent_asin.nunique():,} interactions {len(df):,}")
