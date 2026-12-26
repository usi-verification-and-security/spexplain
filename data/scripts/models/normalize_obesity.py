"""Build the obesity datasets with all features min-max scaled to [0,1].

Usage (from the repository root):
    python data/scripts/models/normalize_obesity.py <dir>

where <dir> contains the original, not normalized data:
    obesity_level.csv               the original dataset (2111 points)
    obesity_test_data_noWeight.csv  the 528 points of the previous obesity_full.csv

- 'Weight' is dropped, as before.
- Categorical columns and the class are encoded as indices in alphabetical order, as before.
- The bounds come from the full dataset, as in the scaled heart_attack datasets.
- obesity_all.csv contains all 2111 points and is used for training.
  It starts with the 528 points of the previous (z-scored) obesity_full.csv, the rest is appended.
- obesity_s100_scaled{,_long,_short,_smoke}.csv contain the same points in the same order
  as the z-scored files of the same names in the branch dev (copied to backup_zscored).
"""
import os
import sys
from collections import Counter

import pandas as pd

source_dir = sys.argv[1]
data_dir = "./data/datasets/obesity"
backup_dir = f"{data_dir}/backup_zscored"  # the previous, z-scored files
target = "NObeyesdad"


def keys(df):
    return [tuple(row) for row in df.astype(float).round(6).values]


original = pd.read_csv(os.path.join(source_dir, "obesity_level.csv")).drop(columns="Weight")
for col in original.columns:
    if not pd.api.types.is_numeric_dtype(original[col]):
        original[col] = original[col].map({v: i for i, v in enumerate(sorted(original[col].unique()))})
previous = pd.read_csv(os.path.join(source_dir, "obesity_test_data_noWeight.csv"))
assert list(previous.columns) == list(original.columns)

# The previous points first, then the remaining ones (respecting duplicates)
to_skip = Counter(keys(previous))
rest = []
for i, key in enumerate(keys(original)):
    if to_skip[key] > 0:
        to_skip[key] -= 1
    else:
        rest.append(i)
assert len(previous) + len(rest) == len(original)
full = pd.concat([previous, original.iloc[rest]], ignore_index=True)

features = [c for c in full.columns if c != target]
lo, hi = full[features].min(), full[features].max()
scaled = ((full[features] - lo) / (hi - lo)).astype(float)
scaled[target] = full[target].astype(int)
assert scaled[features].min().eq(0).all() and scaled[features].max().eq(1).all()

# The row order is unchanged, so the subsets can be located via the previous files
old_full = pd.read_csv(f"{backup_dir}/obesity_full.csv")
assert (old_full[target] == scaled[target][:len(old_full)]).all()
row_of = {key: i for i, key in reversed(list(enumerate(keys(old_full))))}

scaled.to_csv(f"{data_dir}/obesity_all.csv", index=False)
for suffix in ("", "_long", "_short", "_smoke"):
    name = f"obesity_s100_scaled{suffix}.csv"
    subset = pd.read_csv(f"{backup_dir}/{name}")
    rows = [row_of[key] for key in keys(subset)]
    scaled.iloc[rows].to_csv(f"{data_dir}/{name}", index=False)

print("Bounds used for scaling:")
print(pd.DataFrame({"min": lo, "max": hi}).to_string())
