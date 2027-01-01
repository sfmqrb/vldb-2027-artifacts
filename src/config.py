"""Datasets, sizes and parameters of all experiments."""

SEED = 42

# metric, file type
DATASETS = {
    "sift": ("l2", "u8bin"),
    "deep": ("l2", "fbin"),
    "wiki": ("l2", "fbin"),
    "spacev": ("l2", "i8bin"),
    "glove": ("ip", "fbin"),
    "rand64": ("ip", "fbin"),
    "gist": ("l2", "fbin"),
    "openai": ("l2", "fbin"),
}

ALPHA = 1.2  # Vamana
K = [1, 5, 10, 20]
EF_SEARCH = [10, 20, 40, 60, 80, 100, 150, 200, 400, 800, 1600, 3200]
RECALL_TARGETS = [0.90, 0.95, 0.975, 0.99]
RECALL_K = 10
NEIGHBORS = 50  # nearest neighbors of every query in the ground truth: more than the largest k, for ties
MAX_EF_SEARCH = 64000

# M, ef_construction
FIGURE_GRID = {
    "hnsw": [(32, 200), (64, 200), (32, 400), (64, 400)],
    "vamana": [(32, 200), (64, 200), (32, 400), (64, 400)],
}
SWEEP_SIZES = {
    "sift": "31.25K 62.5K 125K 250K 500K 1M 2M 4M 8M 16M 32M 64M 128M".split(),
    "deep": "46.875K 93.75K 187.5K 375K 750K 1.5M 3M 6.25M 12.5M 25M 50M 100M".split(),
    "wiki": "42.75K 85.5K 171K 342K 684K 1.4M 2.7M 5.5M 11M 22M 44M 88M".split(),
    "spacev": "31.25K 62.5K 125K 250K 500K 1M 2M 5M 10M 20M 50M 100M".split(),
    "glove": "37.5K 75K 150K 300K 600K 1.2M".split(),
    "rand64": "31.25K 62.5K 125K 250K 500K 1M 2M 4M".split(),
    "gist": "31.25K 62.5K 125K 250K 500K 1M".split(),
    "openai": "31.25K 62.5K 125K 250K 500K 1M 2M".split(),
}

# The execution levels quick and tour measure every dataset up to SMALL_SIZE, and the datasets of SMALL_END up to
# their size there. The curves of these datasets start at FIRST_SIZE in Figures 2, 3 and 6, and the figures of quick
# and tour draw them from SMALL_FIRST on. The release of this repository holds our queries and our points up to these
# sizes.
SMALL_SIZE = "1M"
SMALL_END = {"sift": "10M", "deep": "10M", "wiki": "2.7M", "spacev": "10M", "openai": "500K"}
FIRST_SIZE = {"sift": "1M", "deep": "750K", "wiki": "684K", "spacev": "1M"}
SMALL_FIRST = {"sift": "125K", "deep": "93.75K", "wiki": "85.5K", "spacev": "125K"}

# The number of queries of a dataset, where it is not the usual one. quick and tour search at most SMALL_QUERIES of
# them: a random sample of the queries of a dataset that has more.
USUAL_QUERIES = 10_000
QUERIES = {"gist": 1_000, "openai": 20_000}
SMALL_QUERIES = 10_000

# explore box, on HNSW
BOX_INDEX = (32, 200)
# the two indexes per size of the execution level tour: that of Figures 2 and 6, and Vamana with its parameters
TOUR_GRID = [("hnsw", *BOX_INDEX), ("vamana", *BOX_INDEX)]
# every dataset at the execution level full; quick and tour take the datasets of Figure 6 in the paper
BOX_SIZES = dict(SWEEP_SIZES)
BOX_SMALL = ["sift", "deep", "glove"]
EXPLORE_BOX_RECALL = 0.95

# billion scale, on Vamana: the powers of ten, and one size between every two of them
BILLION_INDEX = (32, 200)
BILLION_SIZES = {
    "sift": "100K 360K 1M 3.6M 10M 36M 100M 360M 1B".split(),
    "deep": "100K 333K 1M 3.33M 10M 33.3M 100M 333M 1B".split(),
    "spacev": "100K 333K 1M 3.33M 10M 33.3M 100M 333M 1B".split(),
}

LID_K = [500, 1000, 2000, 4000, 8000, 16000]
LID_SIZES = {
    "sift": "31.25K 62.5K 100K 200K 500K 1M 2M 4M 8M 16M 32M 64M 100M 200M 500M 1B".split(),
    "deep": "31.25K 62.5K 100K 200K 400K 750K 1.5M 3M 6.25M 12.5M 25M 50M 100M 200M 500M 1B".split(),
    "wiki": "31.25K 62.5K 100K 171K 342K 684K 1.4M 2.7M 5.5M 11M 22M 44M 88M".split(),
    "spacev": "31.25K 62.5K 100K 200K 500K 1M 2M 5M 10M 20M 50M 100M 200M 500M 1B".split(),
    "glove": "37.5K 75K 150K 300K 600K 1.2M".split(),
    "rand64": "31.25K 62.5K 125K 250K 500K 1M 2M 4M".split(),
    "gist": "31.25K 62.5K 125K 250K 500K 1M".split(),
    "openai": "31.25K 62.5K 125K 250K 500K 1M 2M".split(),
}

EXPERIMENTS = {
    "sweep": SWEEP_SIZES,
    "explore_box": BOX_SIZES,
    "lid": LID_SIZES,
    "billion": BILLION_SIZES,
}
ON_VAMANA = ["billion"]  # the experiments that --hnsw-only leaves out
AT_FULL = ["billion"]  # the experiments that the execution levels quick and tour leave out
# the experiments behind each figure; its datasets are those of the last one
FIGURES = {2: ["sweep"], 3: ["sweep"], 4: ["billion"], 6: ["sweep", "explore_box"], 7: ["lid"]}


def number(size):
    return round(float(size[:-1]) * {"K": 1e3, "M": 1e6, "B": 1e9}[size[-1]])


def sizes(dataset, experiments=EXPERIMENTS):
    return sorted({s for e in experiments for s in EXPERIMENTS[e].get(dataset, [])}, key=number)


def box_sizes(dataset, small=False):
    """The sizes at which the explore box searches a dataset."""
    return [] if small and dataset not in BOX_SMALL else BOX_SIZES.get(dataset, [])


def experiment_sizes(name, dataset, small=False):
    """The sizes of a dataset in an experiment."""
    return box_sizes(dataset, small) if name == "explore_box" else EXPERIMENTS[name].get(dataset, [])


def experiments(small=False, hnsw_only=False, among=EXPERIMENTS):
    """The experiments of a run, out of those in among."""
    left_out = AT_FULL * small + ON_VAMANA * hnsw_only
    return [e for e in among if e not in left_out]


def searched(small=False):
    """The experiments that search indexes, and so need the exact neighbors of the queries."""
    return experiments(small, among=["sweep", "billion"])


def queries(dataset, small=False):
    """The number of queries of a dataset, and with small at the execution levels quick and tour."""
    n = QUERIES.get(dataset, USUAL_QUERIES)
    return min(n, SMALL_QUERIES) if small else n


def small_size(dataset):
    """The size up to which the execution levels quick and tour measure a dataset."""
    return SMALL_END.get(dataset, SMALL_SIZE)


def within(dataset, sizes, max_size=None, small=False):
    """The sizes up to max_size, and with small those of the execution levels quick and tour."""
    tops = [number(s) for s in (max_size, small_size(dataset) if small else None) if s]
    return [s for s in sizes if all(number(s) <= top for top in tops)]


def num_points(dataset, size, rows):
    """None if a smaller size already covers the base."""
    fits = all(number(s) < rows for s in sizes(dataset) if number(s) < number(size))
    return min(number(size), rows) if fits else None


def grid(hnsw_only=False, tour=False):
    """The indexes of the sweep: those of Figure 3, or with tour the two of the execution level tour."""
    indexes = TOUR_GRID if tour else [(a, M, efc) for a in FIGURE_GRID for M, efc in FIGURE_GRID[a]]
    return [index for index in indexes if index[0] == "hnsw" or not hnsw_only]
