"""Figure 6: distance to the query at the entry point, the transition point and in the exploration phase."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerPatch

from common import (chosen, from_first_size, number, parse_args, power_ticks, present, read_table, save, use_small_caps,
                    widened)

FONT = 36.2
WIDTH = 0.24
TICKS = (0.6, 0.8, 1, 1.5, 2, 3, 4)
FINE_TICKS = (0.7, 0.8, 0.9, 1, 1.2, 1.5, 2)  # for a panel whose boxes span a narrow range
NARROW = 2.5  # largest ratio of the ends of such a range
MARGIN = 1.08  # room above the highest and below the lowest whisker
BOXES = {
    "entry": ("Entry Point", "#D55E00", -0.12, dict(facecolor="white")),
    "transition": ("Transition Point", "#0072B2", 0, dict(facecolor="#99C7E1")),
    "exploration": ("Exploration Phase", "#009E73", 0.12, dict(facecolor="white")),
}
STRIPED = "entry"
STRIPE = 4.0


def stripes(ax, patch, x, width, low, mid, top, color):
    """Two diagonal stripes in a box, one below and one above its median."""
    to_data = ax.transData.inverted()
    (x0, y0), (x1, y1), (_, ym) = ax.transData.transform([(x - width / 2, low), (x + width / 2, top), (x, mid)])
    for y in ((y0 + ym) / 2, (ym + y1) / 2):
        (xa, ya), (xb, yb) = to_data.transform([(x0, y - (x1 - x0) / 2), (x1, y + (x1 - x0) / 2)])
        line, = ax.plot([xa, xb], [ya, yb], color=color, linewidth=STRIPE, solid_capstyle="butt", zorder=patch.zorder)
        line.set_clip_path(patch)


class StripedHandle(HandlerPatch):
    def create_artists(self, legend, handle, x, y, width, height, fontsize, trans):
        box = plt.Rectangle((x, y), width, height, facecolor="white", edgecolor=handle.get_edgecolor(),
                            linewidth=handle.get_linewidth(), transform=trans)
        lines = [plt.Line2D([x + f * width - height / 2, x + f * width + height / 2], [y, y + height], transform=trans,
                            color=handle.get_edgecolor(), linewidth=STRIPE, solid_capstyle="butt")
                 for f in (1 / 3, 2 / 3)]
        for line in lines:
            line.set_clip_path(box)
        return [box, *lines]


args = parse_args()
df = read_table(args.results / "explore_box.csv")
df["n"] = df["size"].map(number)
df, out = chosen(from_first_size(df), args)
df["x"] = np.log2(df.n_points)
datasets = present(df)
wide = widened(datasets)
spans = df.groupby("dataset").x.agg(np.ptp) + 1.2

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": FONT,
    "axes.titlesize": FONT * 1.06,
    "axes.labelsize": FONT * 1.03,
    "ytick.labelsize": FONT,
    "xtick.labelsize": FONT,
    "legend.fontsize": FONT * 0.99,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
})
use_small_caps()
# the figure of the paper has one y axis for its panels; with all datasets, every panel has its own
shared = not args.all_datasets
fig, axes = plt.subplots(1, len(datasets), figsize=(17.05 * wide, 6.4), sharey=shared, squeeze=False)
axes = axes[0]
striped = []
for ax, dataset in zip(axes, datasets):
    g = df[df.dataset == dataset].sort_values("x")
    scale = spans[dataset] / spans.max()
    ax.axhline(1, color="black", lw=1.2, zorder=1)
    for quantity, (_, color, offset, fill) in BOXES.items():
        boxes = g[g.quantity == quantity]
        line = dict(color=color, linewidth=2.4)
        drawn = ax.bxp([dict(whislo=b.p5, q1=b.p25, med=b.p50, q3=b.p75, whishi=b.p95) for b in boxes.itertuples()],
                       positions=boxes.x + offset * scale, widths=WIDTH * scale, showfliers=False, manage_ticks=False,
                       patch_artist=True, boxprops=dict(edgecolor=color, linewidth=2.4, **fill),
                       medianprops=dict(color=color, linewidth=3.3), whiskerprops=line, capprops=line)
        if quantity == STRIPED:
            striped += [(ax, patch, b.x + offset * scale, WIDTH * scale, b.p25, b.p50, b.p75, color)
                        for patch, b in zip(drawn["boxes"], boxes.itertuples())]
    ax.set_xticks(*power_ticks(g.n_points))
    ax.set_xlim(g.x.min() - 0.6, g.x.max() + 0.6)
    ax.set_title(dataset, pad=8)
    if not shared:
        low, top = g.p5.min() / MARGIN, MARGIN * g.p95.max()
        ticks = [t for t in (FINE_TICKS if top / low < NARROW else TICKS) if low < t < top]
        ax.set_yscale("log")
        ax.set_ylim(low, top)
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(plt.NullLocator())
if shared:
    top = MARGIN * df.p95.max()
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.6, top)
    ticks = [t for t in TICKS if t < top]
    axes[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].yaxis.set_minor_locator(plt.NullLocator())
axes[0].set_ylabel(r"$d(u, q)\,/\,r_k$")
handles = {quantity: plt.Rectangle((0, 0), 1, 1, edgecolor=color, linewidth=2.4, label=label, **fill)
           for quantity, (label, color, _, fill) in BOXES.items()}
fig.legend(handles=list(handles.values()), handler_map={handles[STRIPED]: StripedHandle()},
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1), handlelength=1.1, columnspacing=0.9, handletextpad=0.35)
fig.supxlabel("Dataset Size (log)", y=0.005, fontsize=FONT * 1.03)
fig.subplots_adjust(top=0.735, bottom=0.19, left=0.085 / wide, right=1 - 0.005 / wide, wspace=0.05 if shared else 0.3)
for box in striped:
    stripes(*box)
save(fig, out, "fig06_explore_box", pad_inches=0.01)
