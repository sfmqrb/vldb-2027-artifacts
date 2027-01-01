"""File formats, recall, searches and results files."""
import contextlib
import csv
import ctypes
import gc
import io
import math
import mmap
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config

DTYPES = {".u8bin": np.uint8, ".i8bin": np.int8, ".fbin": np.float32, ".bin": np.float32}
CHUNK = 1_000_000
READERS = 32  # threads of take
QUERIES = None  # main.py --queries N: only the first N queries
INDEX_KEY = ["dataset", "size", "algorithm", "M", "ef_construction"]
SIZE_KEY = ["dataset", "size"]


def give_back():
    """Returns the memory of released indexes to the system. The C library keeps it otherwise, and the next index
    then needs its own memory on top of that of the index before it."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # another C library
        pass


def read_bin(path):
    """uint32 rows, uint32 dim, vectors."""
    rows, dim = np.fromfile(path, np.uint32, 2).tolist()
    return np.memmap(path, DTYPES[path.suffix], "r", 8, (rows, dim))


@contextlib.contextmanager
def scattered(x):
    """For rows that are read in no order from a file in memory-mapped x: the system then reads only these rows,
    where it would otherwise read a long stretch of the file after each of them."""
    file = getattr(x, "_mmap", None)
    if file is None or not hasattr(mmap, "MADV_RANDOM"):  # an array in memory, or a system without this hint
        yield
        return
    file.madvise(mmap.MADV_RANDOM)
    try:
        yield
    finally:
        file.madvise(mmap.MADV_NORMAL)


def take(x, rows):
    """The given rows of x, in their order. On a disk every row is one access, so several threads read at a time."""
    out = np.empty((len(rows), x.shape[1]), x.dtype)
    bounds = np.linspace(0, len(rows), READERS + 1).astype(int)

    def part(i):
        out[bounds[i]:bounds[i + 1]] = x[rows[bounds[i]:bounds[i + 1]]]

    with scattered(x), ThreadPoolExecutor(READERS) as pool:
        list(pool.map(part, range(READERS)))
    return out


def write_bin(path, x, rows=None):
    n = len(x) if rows is None else len(rows)
    with open(path, "wb") as f:
        np.array([n, x.shape[1]], np.uint32).tofile(f)
        for s in range(0, n, CHUNK):
            (x[s:s + CHUNK] if rows is None else take(x, rows[s:s + CHUNK])).tofile(f)


def read_gt(path):
    q, k = np.fromfile(path, np.uint32, 2).tolist()
    ids = np.fromfile(path, np.uint32, q * k, offset=8).reshape(q, k)
    dists = np.fromfile(path, np.float64, q * k, offset=8 + 4 * q * k).reshape(q, k)
    return ids, dists


def write_gt(path, ids, dists):
    with open(path, "wb") as f:
        np.array(ids.shape, np.uint32).tofile(f)
        ids.astype(np.uint32).tofile(f)
        dists.astype(np.float64).tofile(f)


def base_path(data, dataset):
    return data / dataset / f"base.{config.DATASETS[dataset][1]}"


def load_base(data, dataset, size):
    base = read_bin(base_path(data, dataset))
    return base[:config.num_points(dataset, size, len(base))]


def load_queries(data, dataset):
    return np.array(read_bin(data / dataset / f"query.{config.DATASETS[dataset][1]}")[:QUERIES])


def load_gt(data, dataset, size):
    ids, dists = read_gt(data / dataset / f"gt_{size}.bin")
    return ids[:QUERIES], dists[:QUERIES]


def load_truth(data, dataset, size):
    """Metric, base, queries, neighbor ids, neighbor distances."""
    return (config.DATASETS[dataset][0], load_base(data, dataset, size), load_queries(data, dataset),
            *load_gt(data, dataset, size))


@contextlib.contextmanager
def quiet(on=True):
    """Sends what a library prints to the standard output to /dev/null."""
    if not on:
        yield
        return
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def index_dir(indexes, dataset, size, algorithm, M, ef_construction):
    return indexes / f"{dataset}_{size}_{algorithm}_M{M}_efc{ef_construction}"


def distance(metric, query, points):
    """Squared L2, or minus the inner product."""
    wide = np.int64 if points.dtype.kind in "iu" else np.float64
    q, x = query.astype(wide), np.ascontiguousarray(points, wide)
    return ((x - q) ** 2).sum(1) if metric == "l2" else -(x * q).sum(1)


def hits(truth, found, k):
    """Hits of the first k ids over all queries, with ties."""
    metric, base, queries, ids, dists = truth
    found = found[:, :k].astype(np.int64)
    assert (np.diff(np.sort(found, 1)) > 0).all() and found.min() >= 0 and found.max() < len(base), \
        f"a search returned fewer than {k} points"
    kth = dists[:, k - 1:k]
    where = found[:, :, None] == ids[:, None, :]
    d = np.where(where.any(2), np.take_along_axis(dists, where.argmax(2), 1), np.inf)
    for i in np.flatnonzero(dists[:, k] <= kth[:, 0]):  # ties may go on past the list
        out = ~where[i].any(1)
        d[i, out] = distance(metric, queries[i], base[found[i, out]])
    closer, tied = (d < kth).sum(1), (d == kth).sum(1)
    slots = k - (dists[:, :k] < kth).sum(1)
    assert (closer <= k - slots).all()
    return int((closer + np.minimum(tied, slots)).sum())


def measure(library, index, truth, ks, ef, threads, searched):
    """One row per k."""
    rows = []
    for k in ks:
        asked = k if ef < config.RECALL_K else max(k, config.RECALL_K)
        if (asked, ef) not in searched:
            searched[asked, ef] = library.search(index, truth[2], asked, ef, threads)
        found, total, navigation, exploration = searched[asked, ef]
        assert navigation + exploration == total
        recall = hits(truth, found, k) / (len(found) * k)
        rows.append({"k": k, "ef_search": ef, "n_queries": len(found), "recall": recall, "distance_comp": total,
                     "navigation_comp": navigation, "exploration_comp": exploration})
    return rows


def next_ef(recall, target, total, k, tries):
    """One step of the search for the smallest ef_search that reaches the target."""
    # The fit only selects the next ef_search to test. Each reported cost comes from a search.
    efs = sorted(recall)
    high = next((ef for ef in efs if recall[ef] >= target), config.MAX_EF_SEARCH + 1)
    low = max((ef for ef in efs if ef < high), default=k - 1)
    if low == high - 1:
        return None
    if low < k:
        return k
    a, b = low, high
    if high > config.MAX_EF_SEARCH:
        # To extrapolate, pair low with a tested ef_search at most 80% as large, if available.
        a, b = max((ef for ef in efs if ef <= low / 1.25), default=low), low
    # Fit log(misses) against log(ef_search) at a and b. Aim halfway between
    # the largest passing miss count and the first failing one.
    goal = total - math.ceil(target * total) + 0.5
    # Give zero misses a positive value below half a miss so the log is defined.
    misses = [max((1 - recall[ef]) * total, 0.25) for ef in (a, b)]
    if misses[1] < misses[0]:
        x = math.log(b) + math.log(goal / misses[1]) * math.log(b / a) / math.log(misses[1] / misses[0])
        # Guard exp against overflow. The bracket below limits the actual ef_search.
        ef = round(math.exp(min(x, 30)))
    else:
        ef = config.MAX_EF_SEARCH
    # Keep either remaining interval small enough to bisect within 18 probes total.
    room = 2 ** (17 - tries)
    return min(max(ef, low + 1, high - room), high - 1, low + room)


def search_rows(library, index, truth, ks, threads, target_ks=(config.RECALL_K,)):
    """The ef_search grid for every k, then the recall targets for target_ks."""
    searched = {}
    rows = [row for ef in config.EF_SEARCH for row in measure(library, index, truth, ks, ef, threads, searched)]
    for k in target_ks:
        # both libraries use k when ef_search is below k
        recall = {row["ef_search"]: row["recall"] for row in rows if row["k"] == k and row["ef_search"] >= k}
        total = len(truth[2]) * k

        def add(ef):
            row, = measure(library, index, truth, [k], ef, threads, searched)
            rows.append(row)
            recall[ef] = row["recall"]

        # already searched for a smaller k
        shared = {row["ef_search"] for row in rows if max(k, row["k"]) <= config.RECALL_K <= row["ef_search"]}
        for ef in sorted(shared - set(recall)):
            add(ef)
        for target in config.RECALL_TARGETS:
            tries = 0
            while (ef := next_ef(recall, target, total, k, tries)) is not None:
                add(ef)
                tries += 1
    return rows


def target_row(library, index, truth, k, target, threads):
    """The row of the smallest ef_search at which an index reaches a recall target, found as search_rows finds it."""
    searched, rows = {}, {}

    def add(ef):
        rows[ef], = measure(library, index, truth, [k], ef, threads, searched)

    for ef in config.EF_SEARCH:
        if ef >= k:
            add(ef)
            if rows[ef]["recall"] >= target:
                break
    total, tries = len(truth[2]) * k, 0
    while (ef := next_ef({e: row["recall"] for e, row in rows.items()}, target, total, k, tries)) is not None:
        add(ef)
        tries += 1
    reach = [ef for ef in sorted(rows) if rows[ef]["recall"] >= target]
    assert reach, f"the recall {target} is not reached up to ef_search {config.MAX_EF_SEARCH}"
    return rows[reach[0]]


def fixed_recall_row(path, key, target):
    rows = {}
    if path.exists():
        with open(path, newline="") as f:
            rows = {int(row["ef_search"]): row for row in csv.DictReader(f)
                    if tuple(row[c] for c in INDEX_KEY) == key and int(row["k"]) == config.RECALL_K}
    reach = [ef for ef in sorted(rows) if float(rows[ef]["recall"]) >= target]
    assert reach and (reach[0] == config.RECALL_K or reach[0] - 1 in rows), "run the sweep of this index first"
    return rows[reach[0]]


def done(path, columns):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {tuple(row[c] for c in columns) for row in csv.DictReader(f)}


def append_csv(path, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, rows[0], lineterminator="\n")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        writer.writeheader()
    writer.writerows(rows)
    # several processes may append
    data = text.getvalue().encode()
    with open(path, "ab", buffering=0) as f:
        while data:  # a write may take only a part
            data = data[f.write(data):]
