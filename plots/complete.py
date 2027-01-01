"""Ends with an error unless a results folder holds every measurement that results/ holds. run_all.sh compiles the
paper only from such a folder."""
import argparse
import sys
from pathlib import Path

import pandas as pd

STORED = Path(__file__).resolve().parent.parent / "results"
INDEX = ["dataset", "size", "algorithm", "M", "ef_construction"]
KEYS = {"benchmark.csv": INDEX, "billion.csv": INDEX, "explore_box.csv": ["dataset", "size"],
        "lid.csv": ["dataset", "size"]}


def measured(path, keys):
    if not path.exists():
        return set()
    return set(pd.read_csv(path, dtype=str)[keys].itertuples(index=False, name=None))


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", type=Path, required=True)
args = ap.parse_args()
complete = True
for name, keys in KEYS.items():
    stored = measured(STORED / name, keys)
    lacking = sorted(stored - measured(args.results / name, keys))
    if lacking:
        complete = False
        print(f"{args.results.name}/{name} lacks {len(lacking)} of the {len(stored)} measurements of results/{name}, "
              f"for example {' '.join(lacking[0])}")
if not complete:
    sys.exit(1)
print(f"{args.results.name}/ holds every measurement of results/")
