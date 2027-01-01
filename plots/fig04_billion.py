"""Figure 4: cost at fixed recall of Vamana from 100K to 1B points."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from common import (TARGET_COLOR, TARGET_LINE, TARGET_MARKER, TARGETS, cost_axis, cost_curves, parse_args,
                    present, read_results, save, set_style, size_axis, spread, style_ticks, use_small_caps, write_slope)

FONT = 21.85


def labeled(n):
    """The sizes with a tick: the powers of ten, as the sizes between them would crowd the axis."""
    n = np.unique(n)
    tens = n[10.0 ** np.round(np.log10(n)) == n]
    return tens if len(tens) > 1 else n


args = parse_args()
df = read_results(args.results / "billion.csv")
datasets = present(df)

set_style(FONT * 1.03, FONT * 0.99)
use_small_caps()
fig, axes = plt.subplots(1, len(datasets), figsize=(10.2, 3.06), squeeze=False)
axes = axes[0]
for ax, dataset in zip(axes, datasets):
    curves = cost_curves(df[df.dataset == dataset])
    for target, n, cost in curves:
        ax.plot([n[:-1], n[1:]], [cost[:-1], cost[1:]], color=TARGET_COLOR[target], linestyle=TARGET_LINE[target],
                linewidth=2.4, solid_capstyle="round")
        ax.plot(n, cost, lw=0, color=TARGET_COLOR[target], marker=TARGET_MARKER[target], markersize=6.8,
                markerfacecolor="none", markeredgewidth=1.6)
    curves.sort(key=lambda c: c[2][-1])
    for (target, n, cost), y in zip(curves, spread(np.log10([cost[-1] for _, _, cost in curves]), 0.11)):
        write_slope(ax, 10 ** y, n, cost, color=TARGET_COLOR[target], fontsize=14.82)
    sizes = df.n[df.dataset == dataset]
    size_axis(ax, sizes, room=0.23, at=labeled(sizes))
    cost_axis(ax)
    style_ticks(ax, FONT)
    if np.ptp(np.log10(ax.get_ylim())) > 2.5:
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title(dataset, fontsize=FONT * 1.06)
    ax.set_xlabel("Dataset Size (log)")
axes[0].set_ylabel("Dist. Comp.\n($\\times10^3$, log)", labelpad=2)

handles = [plt.Line2D([], [], color=TARGET_COLOR[t], lw=2.4, linestyle=TARGET_LINE[t], marker=TARGET_MARKER[t],
                      markersize=8, markerfacecolor="none", markeredgewidth=1.7, label=f"recall={100 * t:g}%")
           for t in reversed(TARGETS)]
fig.legend(handles=handles, loc="center", ncol=4, bbox_to_anchor=(0.5, 1.1234), handlelength=1.5, columnspacing=0.7,
           handletextpad=0.3, borderaxespad=0)
fig.tight_layout(pad=0.2, w_pad=0.3, rect=[0, 0, 1, 0.995])
save(fig, args.out, "fig04_billion", pad_inches=0.02)
