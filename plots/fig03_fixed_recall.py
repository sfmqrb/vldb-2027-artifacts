"""Figure 3: cost at fixed recall of HNSW and Vamana on all datasets."""
import matplotlib.pyplot as plt
import numpy as np

from common import (CONFIGS, TARGET_COLOR, TARGET_LINE, TARGET_MARKER, TARGETS, align_ylabels, cost_axis,
                    cost_curves, figure3, parse_args, present, read_results, save, set_style, size_axis,
                    spread, use_small_caps, write_slope)

FONT = 20
TITLE = {"hnsw": "HNSW", "vamana": "Vamana"}
LARGE = ["sift", "deep", "wiki", "spacev"]
WIDTH = 19.04  # of the figure with all columns, in inches
MARGIN = 0.3  # the labels left of the first column, in widths of a column
ENTRY = 2.6  # a legend entry, in inches


def panel_scale(fig, ax):
    """Inches per power of ten on y."""
    return ax.get_position().height * fig.get_figheight() / np.ptp(np.log10(ax.get_ylim()))


def thin_labels(fig, ax):
    """Fewer tick labels on small panels."""
    if panel_scale(fig, ax) < 0.6:
        ax.yaxis.set_minor_formatter(lambda v, pos: f"{v:g}" if f"{v:g}".strip("0.") == "3" else "")


def write_slopes(fig, ax, dataset, curves):
    size = FONT * 0.62
    gap = 1.1 * size / 72 / panel_scale(fig, ax)
    curves = sorted(curves, key=lambda c: c[2][-1])
    ends = np.log10([cost[-1] for _, _, cost in curves])
    y = spread(ends, gap)
    if dataset in LARGE:
        y -= np.mean(y - ends)
    elif dataset == "rand64":
        y -= gap
    for (target, n, cost), height in zip(curves, y):
        write_slope(ax, 10 ** height, n, cost, color=TARGET_COLOR[target], fontsize=size)


args = parse_args()
df = figure3(read_results(args.results / "benchmark.csv"))
datasets = present(df)
# one column for every index of the figure that the results hold
measured = set(zip(df.algorithm, df.M, df.ef_construction))
configs = [c for c in CONFIGS if c in measured]
width = WIDTH * (len(configs) + MARGIN) / (len(CONFIGS) + MARGIN)

set_style(FONT, FONT)
use_small_caps()
fig, axes = plt.subplots(len(datasets), len(configs), figsize=(width, 1.533 * len(datasets) + 1.064),
                         sharex="row", squeeze=False)
curves = {}
for row, dataset in zip(axes, datasets):
    for ax, (algorithm, M, efc) in zip(row, configs):
        g = df[(df.dataset == dataset) & (df.algorithm == algorithm) & (df.M == M) & (df.ef_construction == efc)]
        curves[ax] = cost_curves(g)
        for target, n, cost in curves[ax]:
            ax.plot(n, cost, color=TARGET_COLOR[target], linestyle=TARGET_LINE[target], linewidth=2.6,
                    marker=TARGET_MARKER[target], markersize=6.8, markerfacecolor="none", markeredgewidth=1.6)
        size_axis(ax, df.n[df.dataset == dataset], room=0.29)
        cost_axis(ax)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 1.1, hi * 1.1)
        ax.tick_params(length=3.5)
        ax.tick_params(which="both", labelsize=FONT * 0.88)
        ax.tick_params(axis="y", which="both", pad=1.5)
    row[0].set_ylabel(dataset, labelpad=1, linespacing=1)
for ax, (algorithm, M, efc) in zip(axes[0], configs):
    ax.set_title(f"{TITLE[algorithm]}, $M$={M}\n$ef_{{\\mathrm{{construction}}}}$={efc}", pad=10, linespacing=1.05)
fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0, rect=[0, 0, 1, 0.972])
fig.subplots_adjust(wspace=0.25)

for row, dataset in zip(axes, datasets):
    for ax in row:
        thin_labels(fig, ax)
        if curves[ax]:
            write_slopes(fig, ax, dataset, curves[ax])

pt = fig.dpi / 72
align_ylabels(fig, axes[:, 0], 2)
fig.canvas.draw()
top = max(ax.title.get_window_extent().y1 for ax in axes[0])
handles = [plt.Line2D([], [], color=TARGET_COLOR[t], lw=2.6, linestyle=TARGET_LINE[t], marker=TARGET_MARKER[t],
                      markersize=10, markerfacecolor="none", markeredgewidth=1.8, label=f"recall={100 * t:g}%")
           for t in reversed(TARGETS)]
# as many legend entries in a row as the width of the figure holds
columns = max(c for c in (1, 2, len(handles)) if c == 1 or c * ENTRY <= width)
rows = len(handles) // columns
fig.legend(handles=handles, loc="center", ncol=columns,
           bbox_to_anchor=(0.5, (top + (18 + 14 * (rows - 1)) * pt) / fig.bbox.height),
           handlelength=2.0, columnspacing=1.4, handletextpad=0.5, borderaxespad=0)
bottom = min(ax.get_tightbbox().y0 for ax in axes[-1])
fig.text(0.5, (bottom - 2 * pt) / fig.bbox.height, "Dataset Size (log)", ha="center", va="top", fontsize=FONT)
left = min(ax.yaxis.label.get_window_extent().x0 for ax in axes[:, 0])
fig.text((left - 2) / fig.bbox.width, 0.5, r"Dist. Comp. ($\times10^3$, log)", rotation=90, ha="right", va="center",
         fontsize=FONT)
save(fig, args.out, "fig03_fixed_recall", pad_inches=0)
