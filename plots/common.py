"""Helpers shared by the plotting scripts."""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config  # noqa: E402

matplotlib.use("Agg")

SPELLING = {"sift": "SIFT", "deep": "DEEP", "wiki": "Wiki", "spacev": "SpaceV",
            "glove": "GloVe", "rand64": "Rand64", "gist": "GIST", "openai": "OpenAI"}
DATASETS = list(SPELLING)
PAPER_DATASETS = ["sift", "deep", "glove"]  # those of Figures 2 and 6
PREVIEW = {"on": False, "dpi": 100}  # --png: a PNG next to the figure
NAME_PATTERN = re.compile(r"\b(" + "|".join(DATASETS) + r")\b")

# the font of the paper's figures, then fonts of the same widths
SERIF = ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Times", "STIXGeneral", "DejaVu Serif"]
SMALL_CAPS = "TeX Gyre Termes"
COLUMNS = ["dataset", "size", "algorithm", "M", "ef_construction", "k", "ef_search", "n_queries", "recall",
           "distance_comp", "navigation_comp", "exploration_comp", "build_distance_comp"]
MAX_EF_SEARCH = 64000
CONFIGS = [("hnsw", 32, 200), ("hnsw", 64, 200), ("hnsw", 32, 400), ("hnsw", 64, 400),
           ("vamana", 32, 200), ("vamana", 64, 200), ("vamana", 32, 400), ("vamana", 64, 400)]
TARGETS = [0.90, 0.95, 0.975, 0.99]
TARGET_COLOR = {0.90: "#A50F15", 0.95: "#FB6A4A", 0.975: "#6BAED6", 0.99: "#08519C"}
TARGET_MARKER = {0.90: "^", 0.95: "D", 0.975: "s", 0.99: "o"}
TARGET_LINE = {0.90: ":", 0.95: "-.", 0.975: "--", 0.99: "-"}


def parse_args():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=root / "figures")
    parser.add_argument("--all-datasets", action="store_true",
                        help="Figures 2 and 6 with every dataset of the results, into the subfolder full/")
    parser.add_argument("--png", action="store_true", help="save the figure as a PNG too")
    args = parser.parse_args()
    PREVIEW["on"] = args.png
    return args


def number(size):
    return float(size[:-1]) * {"K": 1e3, "M": 1e6, "B": 1e9}[size[-1]]


def nothing(why):
    """Ends a script that has nothing to draw."""
    print(f"skipped: {why}")
    sys.exit()


def read_table(path):
    if not path.exists():
        nothing(f"no {path.name}")
    return pd.read_csv(path)


def read_results(path, needed=True):
    """Without the file, a script ends, or goes on with its other files if needed is False."""
    df = read_table(path) if needed or path.exists() else pd.DataFrame(columns=COLUMNS)
    df["n"] = df["size"].map(number)
    df["cost"] = df.distance_comp / df.n_queries
    return df


def in_configs(df):
    return pd.Series(zip(df.algorithm, df.M, df.ef_construction), df.index).isin(CONFIGS)


def from_first_size(df):
    """Every dataset from its first size in the paper on. A dataset whose measurements end where the execution levels
    quick and tour end, or before, is drawn from its first size at these execution levels on, and whole if it ends
    before that."""
    paper = df.dataset.map({d: number(s) for d, s in config.FIRST_SIZE.items()}).fillna(0)
    small = df.dataset.map({d: number(s) for d, s in config.SMALL_FIRST.items()}).fillna(0)
    end = df.dataset.map({d: number(config.small_size(d)) for d in config.FIRST_SIZE})
    beyond = df.groupby("dataset").n.transform("max") > end
    first = paper.where(beyond, small)
    reached = df.dataset.isin(df[df.n >= first].dataset)
    return df[(df.n >= first) | ~reached]


def figure3(df):
    return from_first_size(df[(df.k == 10) & in_configs(df)])


def ordered(names):
    """The datasets of the paper in its order, then any other."""
    return [d for d in DATASETS if d in set(names)] + sorted(set(names) - set(DATASETS))


def present(df):
    found = ordered(df.dataset)
    if not found:
        nothing("the results have no dataset of this figure")
    return found


def chosen(df, args):
    """The rows of a figure that the paper draws for PAPER_DATASETS, and where to save it. With --all-datasets: the
    rows of all datasets and the subfolder full/, if they hold a dataset beyond those of the paper."""
    if not args.all_datasets:
        return df[df.dataset.isin(PAPER_DATASETS)], args.out
    if set(df.dataset) <= set(PAPER_DATASETS):
        nothing("the results have no dataset beyond those of this figure in the paper")
    return df, args.out / "full"


def widened(datasets):
    """How many times wider a figure of three columns is drawn with these datasets."""
    return max(1, len(datasets) / len(PAPER_DATASETS))


def fixed_recall(g, target):
    """The row of the smallest ef_search that reaches the recall target, or None."""
    g = g[g.ef_search >= g.k].sort_values("ef_search")
    reach = g[g.recall >= target]
    if reach.empty:
        assert (g.ef_search == MAX_EF_SEARCH).any(), "run the sweep of this index"
        return None
    row = reach.iloc[0]
    assert row.ef_search == row.k or (g.ef_search == row.ef_search - 1).any(), "run the sweep of this index"
    return row


def cost_curve(df, target):
    """Sizes, and thousands of distance computations per query."""
    rows = [fixed_recall(g, target) for _, g in df.groupby("n")]
    rows = df.loc[[row.name for row in rows if row is not None]]
    return rows.n.to_numpy(), rows.cost.to_numpy() / 1e3


def cost_curves(df):
    """(target, sizes, cost) of every recall target that is reached."""
    curves = [(target, *cost_curve(df, target)) for target in TARGETS]
    return [curve for curve in curves if len(curve[1])]


def slope_label(n, cost):
    return f"{np.polyfit(np.log(n), np.log(cost), 1)[0]:.2f}" if len(n) > 1 else ""


def write_slope(ax, y, n, cost, **kwargs):
    """The slope label at height y, flush with the right end of the x axis."""
    return ax.text(1, y, slope_label(n, cost), transform=ax.get_yaxis_transform(), ha="right", va="center", **kwargs)


def spread(y, gap):
    """Moves ascending values up until they are at least gap apart."""
    y = list(y)
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + gap)
    return np.array(y)


def plain_label(v, pos=None):
    """Tick labels at 1, 2 and 5 x 10^k."""
    label = f"{v:g}"
    return label if label.strip("0.") in ("1", "2", "5") else ""


def cost_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2.0, 10.0), numticks=200))
    ax.yaxis.set_major_formatter(plain_label)
    ax.yaxis.set_minor_formatter(plain_label)


def power_ticks(n):
    """Powers of two on a size axis, from the first one not below the largest size down, and their labels: one at
    every second power, or at both where the sizes span only two powers, so that an axis does not show a single
    label."""
    lo, hi = np.log2([np.min(n), np.max(n)])
    powers = np.arange(np.ceil(hi - 0.2), lo, -1)
    if not len(powers):  # one size
        powers = np.array([np.round(hi)])
    step = 1 if len(powers) == 2 else 2
    return powers, [f"$2^{{{p:.0f}}}$" if i % step == 0 else "" for i, p in enumerate(powers)]


def size_axis(ax, n, room=0.05, at=None):
    """Ticks at powers of two.

    at: only the powers closest to these sizes. room: right of the largest size, relative to the range.
    """
    lo, hi = np.log2([np.min(n), np.max(n)])
    powers, labels = power_ticks(n)
    if at is not None:
        powers = np.log2(np.unique(at)).round()
        labels = [f"$2^{{{p:.0f}}}$" for p in powers]
    ax.set_xscale("log")
    ax.set_xticks(2 ** powers, labels)
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    span = hi - lo or 1
    ax.set_xlim(2 ** (lo - 0.05 * span), 2 ** max(hi + room * span, powers.max()))


def style_ticks(ax, size):
    ax.tick_params(length=3.0)
    ax.tick_params(which="both", labelsize=size)
    ax.tick_params(axis="y", which="both", pad=2.0)


def align_ylabels(fig, axes, gap):
    """Puts the y labels in line, gap points left of the widest tick label."""
    fig.canvas.draw()
    left = []
    for ax in axes:
        lo, hi = sorted(ax.get_ylim())
        left += [t.get_window_extent().x0 for t in ax.get_yticklabels(which="both")
                 if t.get_text() and lo <= t.get_position()[1] <= hi]
    if not left:
        return
    for ax in axes:
        ax.yaxis.set_label_coords((min(left) - gap * fig.dpi / 72) / fig.bbox.width, 0.5,
                                  transform=blended_transform_factory(fig.transFigure, ax.transAxes))


def set_style(label_size, legend_size):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": label_size,
        "axes.titlesize": label_size,
        "xtick.labelsize": label_size,
        "ytick.labelsize": label_size,
        "legend.fontsize": legend_size,
        "legend.frameon": False,
    })


def has_font(name):
    try:
        font_manager.findfont(name, fallback_to_default=False)
    except ValueError:
        return False
    return True


def small_caps(fig):
    fig.canvas.draw()
    for text in fig.findobj(Text):
        spans = [m.span() for m in NAME_PATTERN.finditer(text.get_text())]
        if spans:
            text.set_text(NAME_PATTERN.sub(lambda m: SPELLING[m[0]], text.get_text()))
            if has_font(SMALL_CAPS):
                text.set_fontfamily(SMALL_CAPS)
                text.set_fontfeatures([f"smcp[{a}:{b}]" for a, b in spans])


def use_small_caps():
    """Sets the dataset names in small caps before every layout and save."""
    # Set the font before labels are measured. Figures without tight_layout get it when saved.
    def patch(method):
        def wrapped(fig, *args, **kwargs):
            small_caps(fig)
            return method(fig, *args, **kwargs)
        return wrapped
    Figure.tight_layout = patch(Figure.tight_layout)
    Figure.savefig = patch(Figure.savefig)


def save(fig, out, name, **kwargs):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None}, **kwargs)
    if PREVIEW["on"]:
        fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=PREVIEW["dpi"], metadata={"Software": None},
                    **kwargs)
    print(f"wrote {path}")
