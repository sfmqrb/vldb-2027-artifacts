"""Pearson correlation between the growth of LID and of the search cost, over consecutive sizes of Figure 3."""
import numpy as np
import pandas as pd

from common import TARGETS, cost_curve, figure3, nothing, parse_args, present, read_results, read_table

INDEX = ["algorithm", "M", "ef_construction"]
K = [500, 2000, 8000]

args = parse_args()
sweep = figure3(read_results(args.results / "benchmark.csv"))
lid = read_table(args.results / "lid.csv")

steps = []
for dataset in present(sweep):
    g = lid[lid.dataset == dataset].sort_values("n_points")
    if g.empty:
        continue
    curves = [cost_curve(g, target) for _, g in sweep[sweep.dataset == dataset].groupby(INDEX) for target in TARGETS]
    # one column per curve; a curve that lacks a size has no growth in the two steps next to it
    log_cost = pd.DataFrame({i: pd.Series(np.log2(cost), n) for i, (n, cost) in enumerate(curves)}).sort_index()
    log_n = np.log2(log_cost.index.to_numpy())
    growth = {"cost": log_cost.diff().mean(axis=1).to_numpy()[1:] / np.diff(log_n)}
    for k in K:
        median = np.interp(log_n, np.log2(g.n_points), g[f"lid_k{k}_median"])
        growth[k] = np.diff(median) / np.diff(log_n)
    steps.append(pd.DataFrame(growth).dropna())
steps = pd.concat(steps) if steps else pd.DataFrame()
if steps.empty:
    nothing("no dataset has two sizes")

table = pd.DataFrame({"k": K, "steps": len(steps), "correlation": [round(steps.cost.corr(steps[k]), 2) for k in K]})
table.to_csv(args.results / "lid_correlation.csv", index=False)
print(table.to_string(index=False))
