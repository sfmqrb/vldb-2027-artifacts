"""Fits the power law a N^c and the poly-logarithm a (log N)^b to every index of Figures 3 and 4 at all its measured
sizes, and writes fits.csv."""
import numpy as np
import pandas as pd

from common import TARGETS, cost_curve, in_configs, nothing, ordered, parse_args, read_results

INDEX = ["algorithm", "M", "ef_construction"]
GROUPS = {"five sparse": ["sift", "deep", "glove", "rand64", "gist"],
          "wiki+spacev+openai": ["wiki", "spacev", "openai"]}
MODELS = ["power", "polylog", "polylog_b_0_to_3"]


def rmse(x, y, low=-np.inf, high=np.inf):
    """Root-mean-square relative error, in percent, of the least squares fit y = intercept + slope x with
    low <= slope <= high, for logarithms y of the cost."""
    slope = np.clip(np.polyfit(x, y, 1)[0], low, high)
    return 100 * np.sqrt(np.mean((np.exp(y.mean() + slope * (x - x.mean()) - y) - 1) ** 2))


def fits(df):
    """RMSE of the three models on every curve."""
    df = df[df.k == 10]
    rows = []
    for (dataset, *_), g in df.groupby(["dataset", *INDEX]):
        for target in TARGETS:
            n, cost = cost_curve(g, target)
            if len(n) < 3:
                continue
            log_n, log_cost = np.log(n), np.log(cost)
            rows.append({"dataset": dataset, "power": rmse(log_n, log_cost),
                         "polylog": rmse(np.log(log_n), log_cost, low=0),
                         "polylog_b_0_to_3": rmse(np.log(log_n), log_cost, low=0, high=3)})
    return pd.DataFrame(rows, columns=["dataset", *MODELS])


def table(figure, curves):
    """Average and median over the curves of the RMSE of every model, and the number of curves on which the power law
    has the smaller RMSE."""
    groups = {d: curves[curves.dataset == d] for d in ordered(curves.dataset)}
    for name, datasets in GROUPS.items():
        if set(datasets) <= set(curves.dataset):
            groups[name] = curves[curves.dataset.isin(datasets)]
    rows = []
    for name, g in groups.items():
        rows.append({"figure": figure, "dataset": name, "curves": len(g),
                     **{f"{statistic}_rmse_{m}": round(of(g[m]), 2)
                        for m in MODELS for statistic, of in (("average", np.mean), ("median", np.median))},
                     **{f"power_better_than_{m}": (g.power < g[m]).sum() for m in MODELS[1:]}})
    return pd.DataFrame(rows)


args = parse_args()
sweep = read_results(args.results / "benchmark.csv")
sweep = sweep[in_configs(sweep)]
billion = read_results(args.results / "billion.csv", needed=False)
result = pd.concat([table("Figure 3", fits(sweep)), table("Figure 4", fits(billion))])
if result.empty:
    nothing("no curve has three sizes")
result.to_csv(args.results / "fits.csv", index=False)
print(result.to_string(index=False))
