"""Figure 7: LID as the dataset grows. Also prints the LID column of Table 2."""
import matplotlib.pyplot as plt
import numpy as np

from common import SERIF, number, parse_args, present, read_table, save, use_small_caps

FONT = 37.9
K = {500: "500", 2000: r"2\mathrm{K}", 8000: r"8\mathrm{K}"}
# Matplotlib measures the labels without small caps, which are wider: add thin (U+2009) and hair (U+200A) spaces.
PAD = {"wiki": "\u200a", "spacev": "\u200a", "glove": "\u2009\u2009", "rand64": "\u2009", "openai": "\u200a"}
LEFT = -0.03
STYLE = {
    "sift": ("#56B4E9", "v"), "deep": ("#009E73", "o"), "wiki": ("#882255", "P"), "spacev": ("#CC79A7", "h"),
    "glove": ("#E69F00", "^"), "rand64": ("#000000", "X"), "gist": ("#D55E00", "s"), "openai": ("#0072B2", "D"),
}

args = parse_args()
df = read_table(args.results / "lid.csv")
df["x"] = np.log2(df.n_points)
datasets = present(df)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": SERIF,
    "mathtext.fontset": "stix",
    "font.size": FONT,
    "axes.titlesize": FONT,
    "axes.labelsize": FONT,
    "xtick.labelsize": FONT,
    "ytick.labelsize": FONT,
    "legend.fontsize": 36,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
})
use_small_caps()
fig, axes = plt.subplots(1, 3, figsize=(17.05, 4.85), sharex=True, sharey=True)
for ax, (k, name) in zip(axes, K.items()):
    for dataset in datasets:
        color, marker = STYLE.get(dataset, ("#777777", "*"))
        g = df[df.dataset == dataset].sort_values("x")
        ax.fill_between(g.x, g[f"lid_k{k}_p25"], g[f"lid_k{k}_p75"], color=color, alpha=0.12, linewidth=0)
        ax.plot(g.x, g[f"lid_k{k}_median"], color=color, linewidth=3.3, marker=marker, markersize=14.3,
                markerfacecolor="none", markeredgewidth=3.0, label=dataset)
    ax.text(0.97, 0.92, f"$k = {name}$", transform=ax.transAxes, ha="right", va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=1.0))
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("Dataset Size (log)")

ax = axes[0]
ax.set_ylabel("LID")
ax.set_yticks([20, 40])
lo, hi = df.x.min() - 0.4, df.x.max() + 0.9
ax.set_xlim(lo, hi)
ax.set_xticks(np.arange(np.ceil(df.x.max()), lo, -3))
ax.xaxis.set_major_formatter(lambda v, pos: f"$2^{{{v:.0f}}}$")
lo, hi = df[[f"lid_k{k}_p25" for k in K]].min().min(), df[[f"lid_k{k}_p75" for k in K]].max().max()
ax.set_ylim(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo))

handles, names = ax.get_legend_handles_labels()
names = [name + PAD.get(name, "") for name in names]
fig.legend(handles, names, loc="upper left", ncol=len(names), mode="expand", bbox_to_anchor=(LEFT, 0.95, 0.999 - LEFT, 0),
           handlelength=1.0, columnspacing=0, handletextpad=0.2, borderpad=0, borderaxespad=0)
fig.subplots_adjust(top=0.84, bottom=0.207, left=0.045, right=0.999, wspace=0.09)
save(fig, args.out, "fig07_lid", pad_inches=0.01)

df["n"] = df["size"].map(number)
for dataset in datasets:
    g = df[df.dataset == dataset].sort_values("n")
    if g.n.min() <= 1e6 <= g.n.max():
        print(f"{dataset:8}{np.interp(6, np.log10(g.n), g.lid_k500_mean):6.1f}")
