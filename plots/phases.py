"""Prints the median exploration share of the cost at every recall target of Figures 3 and 4."""
import numpy as np

from common import TARGETS, figure3, fixed_recall, parse_args, read_results

INDEX = ["dataset", "size", "algorithm", "M", "ef_construction"]


def shares(df, target):
    rows = [fixed_recall(g, target) for _, g in df.groupby(INDEX)]
    return [100 * row.exploration_comp / row.distance_comp for row in rows if row is not None]


args = parse_args()
sweep = figure3(read_results(args.results / "benchmark.csv"))
billion = read_results(args.results / "billion.csv", needed=False)
for target in TARGETS:
    share = np.concatenate([shares(df, target) for df in (sweep, billion)])
    if len(share):
        print(f"{'Figures 3 and 4' if len(billion) else 'Figure 3'}, recall {100 * target:g}%: "
              f"median {np.median(share):.0f}%, {len(share)} points")
