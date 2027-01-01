"""Figure 2: cost and recall of HNSW with fixed parameters as the dataset grows."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from common import (align_ylabels, chosen, cost_axis, figure3, parse_args, present, read_results, save, set_style,
                    size_axis, style_ticks, use_small_caps, widened)

FONT = 23.4
STYLE = {
    200: ("#08519C", (0, (7, 1.8)), "v"),
    100: ("#3182BD", (0, (5, 1.2, 1, 1.2, 1, 1.2)), "D"),
    40: ("#6BAED6", (0, (3, 1, 1, 1)), "^"),
    20: ("#FB6A4A", (0, (4, 1.6)), "o"),
    10: ("#A50F15", (0, (1, 1.4)), "s"),
}


args = parse_args()
df = figure3(read_results(args.results / "benchmark.csv"))
df["cost"] /= 1e3
df["error"] = 1 - df.recall
df, out = chosen(df[(df.algorithm == "hnsw") & (df.M == 32) & (df.ef_construction == 200)], args)
datasets = present(df)

set_style(FONT * 1.03, FONT * 0.94)
use_small_caps()
fig, axes = plt.subplots(2, len(datasets), figsize=(10.4 * widened(datasets), 5.35), sharex="col", squeeze=False)
for column, dataset in zip(axes.T, datasets):
    for ax, y in zip(column, ["cost", "error"]):
        for ef, (color, dashes, marker) in reversed(STYLE.items()):
            g = df[(df.dataset == dataset) & (df.ef_search == ef)].sort_values("n")
            ax.plot(g.n, g[y], color=color, linestyle=dashes, linewidth=2.6, marker=marker, markersize=6.8,
                    markerfacecolor="none", markeredgewidth=1.6)
        size_axis(ax, df.n[df.dataset == dataset])
        cost_axis(ax)
        style_ticks(ax, FONT)
    column[0].set_title(dataset, fontsize=FONT * 1.06, pad=14)
    column[1].set_xlabel("Dataset Size (log)")

for ax in axes[1]:
    ax.invert_yaxis()
    hi, lo = ax.get_ylim()
    ticks = [0.1, 0.01, 0.001] if hi / lo > 100 else [0.2, 0.1, 0.05, 0.01]
    ax.set_yticks(ticks, [f"{100 * (1 - t):.4g}" for t in ticks])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(hi, lo)
axes[0, 0].set_ylabel("Dist. Comp.\n($\\times10^3$, log)")
axes[1, 0].set_ylabel("Recall (%)")
fig.tight_layout(pad=0.1, h_pad=0.15, w_pad=0, rect=[0, 0, 1, 0.95])

align_ylabels(fig, axes[:, 0], 3)
top = max(ax.title.get_window_extent().y1 for ax in axes[0])
handles = [plt.Line2D([], [], color=color, lw=2.6, linestyle=dashes, marker=marker, markersize=8,
                      markerfacecolor="none", markeredgewidth=1.7, label=rf"$ef_{{\mathrm{{search}}}}={ef}$")
           for ef, (color, dashes, marker) in STYLE.items()]
fig.legend(handles=handles, loc="lower center", ncol=len(handles),
           bbox_to_anchor=(0.5, (top + 2 * fig.dpi / 72) / fig.bbox.height),
           handlelength=1.4, columnspacing=0.4, handletextpad=0.25, borderaxespad=0)
save(fig, out, "fig02_fixed_setup", pad_inches=0.02)
