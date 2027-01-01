"""Prepares the base, the queries and the exact neighbors of a dataset.

    python src/prepare.py glove
"""
import argparse
import hashlib
import itertools
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np

import config
import utils

HELD_OUT = 10_000  # queries taken from the base of a dataset that has no query file
COPY = 1e-3  # a vector closer to a query than this counts as a copy of it
DIRECTIONS = 5  # random directions along which not_a_copy looks for the vectors near a query
BLOCK = 2**27  # values of the vectors that each thread of not_a_copy holds at a time
OURS = Path(__file__).resolve().parent.parent / "datasets"
CHECKSUMS = OURS / "data.sha256"

# base and query file; SpaceV and GloVe have our queries, which are points of the dataset and lie in datasets/
RAW = {
    "sift": ("base.1B.u8bin", "query.public.10K.u8bin"),
    "deep": ("base.1B.fbin", "query.public.10K.fbin"),
    "wiki": ("base.88M.fbin", "queries.fbin"),
    "spacev": ("spacev1b_base.i8bin", OURS / "spacev_query.i8bin"),
    "glove": ("glove.2024.wikigiga.100d.txt", OURS / "glove_query.fbin"),
    "gist": ("gist_base.fvecs", "gist_query.fvecs"),
    "openai": ("openai_base.bin", "openai_query.bin"),
}


def read_raw(path):
    if path.suffix == ".fvecs":
        x = np.memmap(path, np.float32, "r")
        return x.reshape(-1, int(x[:1].view(np.int32)[0]) + 1)[:, 1:]
    if path.suffix == ".txt":
        with open(path) as f:
            lines = (line.split() for line in f)
            return np.stack([np.array(line[-100:], np.float32) for line in lines if len(line) > 100])
    return utils.read_bin(path)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def distinct_rows(x):
    """First occurrence of every distinct row, by a 64-bit hash."""
    width = x.shape[1] * x.itemsize
    words = -(-width // 4)
    weights = np.random.default_rng(config.SEED).integers(2**63, size=words, dtype=np.uint64) * 2 + 1
    step = utils.CHUNK // 10
    hashes = np.empty(len(x), np.uint64)
    for s in range(0, len(x), step):
        block = np.array(x[s:s + step])
        if width % 4:  # rows of a width that is no multiple of a word are filled up with zeros
            block = np.pad(block.view(np.uint8).reshape(len(block), width), ((0, 0), (0, 4 * words - width)))
        hashes[s:s + step] = (block.view(np.uint32) * weights).sum(1)
    # the rows in the order of their hashes, equal hashes in the order of the rows
    order = np.argsort(hashes, kind="stable")
    first = np.ones(len(x), bool)
    for s in range(1, len(x), utils.CHUNK):
        block = hashes[order[s - 1:s + utils.CHUNK]]
        first[s:s + utils.CHUNK] = block[1:] != block[:-1]
    del hashes
    rows = order[first]
    del order
    rows.sort()
    return rows


def not_a_copy(x, q):
    """False for the copies of the queries: the vectors closer than COPY to their nearest query."""
    q = q.astype(np.float32)
    # Comparing every vector with every query takes long, and nearly all vectors are far from all queries.
    # Cells that are wider than COPY tell them apart: along any direction, a copy of a query lies in the cell of
    # that query or in a cell next to it. Few vectors do so along several random directions at once, and only
    # they are compared with the queries.
    rng = np.random.default_rng(config.SEED)
    directions = rng.standard_normal((q.shape[1], DIRECTIONS))
    directions /= np.linalg.norm(directions, axis=0)
    weights = rng.integers(2**63, size=DIRECTIONS, dtype=np.uint64) * 2 + 1

    def cells(vectors):  # one hash for the cells of every vector along all directions, each cell moved by an offset
        c = np.floor(vectors @ directions / (2 * COPY)).astype(np.int64)
        return lambda offset=0: ((c + offset).view(np.uint64) * weights).sum(1)

    # the cells of the queries and all cells around them; two cells with one hash only add vectors to compare
    of_queries = cells(q)
    around = itertools.product((-1, 0, 1), repeat=DIRECTIONS)
    wanted = np.unique(np.concatenate([of_queries(np.array(offset)) for offset in around]))
    step = BLOCK // x.shape[1]  # vectors of a block, so that its memory does not grow with the dimensions

    def near_a_query(s):  # the vectors of a block that lie in one of these cells
        mine = cells(x[s:s + step])()
        at = np.minimum(np.searchsorted(wanted, mine), len(wanted) - 1)
        return s + np.flatnonzero(wanted[at] == mine)

    with ThreadPoolExecutor(4) as pool:  # few threads, as each of them holds a block
        rows = np.concatenate(list(pool.map(near_a_query, range(0, len(x), step))))
    keep = np.ones(len(x), bool)
    for s in range(0, len(rows), step):
        block = utils.take(x, rows[s:s + step]).astype(np.float32)
        nearest = faiss.knn(block, q, 1)[1][:, 0]
        keep[rows[s:s + step]] = ((block - q[nearest]) ** 2).sum(1) >= COPY ** 2
    return keep


def load(dataset, raw, n):
    """Vectors, their order in the base, queries."""
    if dataset == "rand64":
        x = unit(np.random.default_rng(config.SEED).standard_normal((n, 64)).astype(np.float32))
        return x, np.arange(n), unit(np.random.default_rng(43).standard_normal((10_000, 64)).astype(np.float32))

    base, queries = RAW[dataset]
    x = read_raw(raw / dataset / base)
    if dataset == "glove":
        x = unit(x)
    rows = distinct_rows(x)
    if queries:
        q = np.array(read_raw(raw / dataset / queries))  # a path of OURS stays as it is
        rows = rows[not_a_copy(x, q)[rows]]
        np.random.default_rng(config.SEED).shuffle(rows)
        return x, rows, q
    np.random.default_rng(config.SEED).shuffle(rows)
    q, p = utils.take(x, rows[:HELD_OUT]), rows[HELD_OUT:]
    return x, p[not_a_copy(x, q)[p]], q


def sample(q, n):
    """n of the queries, chosen at random, in their order."""
    return q[np.sort(np.random.default_rng(config.SEED).choice(len(q), n, replace=False))]


def candidates(data, dataset, sizes, q, count):
    """The nearest points of every query at each size, in float32."""
    metric = config.DATASETS[dataset][0]
    q = q.astype(np.float32)
    ids, dists = np.empty((len(q), 0), np.int64), np.empty((len(q), 0), np.float32)
    seen = 0
    for size in sizes:
        base = utils.load_base(data, dataset, size)
        while seen < len(base):
            x = base[seen:seen + utils.CHUNK].astype(np.float32)
            d, i = faiss.knn(q, x, count, metric=faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT)
            ids = np.hstack([ids, i + seen])
            dists = np.hstack([dists, d if metric == "l2" else -d])
            best = np.argsort(dists, axis=1, kind="stable")[:, :count]
            ids, dists = np.take_along_axis(ids, best, 1), np.take_along_axis(dists, best, 1)
            seen += len(x)
        yield ids


def exact(metric, base, q, ids):
    """Sorts the candidates by exact distance, then id."""
    ids = np.sort(ids, 1)
    assert (np.diff(ids) > 0).all() and ids.min() >= 0 and ids.max() < len(base)
    with utils.scattered(base):
        dists = np.stack([utils.distance(metric, query, base[near]) for query, near in zip(q, ids)])
    order = np.argsort(dists, axis=1, kind="stable")
    return np.take_along_axis(ids, order, 1), np.take_along_axis(dists, order, 1)


def whole(path, queries):
    """A ground-truth file of all queries, written to its end."""
    return path.exists() and path.stat().st_size == 8 + 12 * queries * config.NEIGHBORS


def ground_truth(data, dataset, sizes, q):
    metric = config.DATASETS[dataset][0]
    for size, ids in zip(sizes, candidates(data, dataset, sizes, q, config.NEIGHBORS)):
        ids, dists = exact(metric, utils.load_base(data, dataset, size), q, ids)
        utils.write_gt(data / dataset / f"gt_{size}.bin", ids, dists)
        print(f"{dataset} {size}: ground truth of {len(q)} queries", flush=True)


def checksums(data, dataset, sizes, sampled=False):
    """SHA-256 of the queries, and of the vectors of the base up to each size. sampled: the queries are the sample
    of the execution levels quick and tour, which has a checksum of its own."""
    sums = {"small_queries" if sampled else "queries": hashlib.sha256(utils.load_queries(data, dataset)).hexdigest()}
    base = utils.read_bin(utils.base_path(data, dataset))
    points, seen = hashlib.sha256(), 0
    for size in sizes:
        n = config.num_points(dataset, size, len(base)) or seen
        while seen < n:
            block = base[seen:min(seen + utils.CHUNK // 10, n)]
            points.update(block)
            seen += len(block)
        sums[size] = points.copy().hexdigest()
    return {f"{dataset}/{name}": s for name, s in sums.items()}


def check(dataset, sums, ignore):
    """Compares with the checksums of our data."""
    ours = dict(reversed(line.split()) for line in CHECKSUMS.read_text().splitlines() if not line.startswith("#"))
    known = [name for name in sums if name in ours]
    wrong = [name for name in known if sums[name] != ours[name]]
    if wrong and not ignore:
        sys.exit(f"{' '.join(wrong)}: not the vectors of datasets/data.sha256 (--ignore-checksums goes on)")
    if known:
        print(f"{dataset}: {len(known) - len(wrong)} of {len(known)} checksums match datasets/data.sha256", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=config.DATASETS)
    ap.add_argument("--max-size", metavar="SIZE", help="largest size to prepare, e.g. 10M (default: all)")
    ap.add_argument("--small", action="store_true", help="only the sizes of the execution levels quick and tour")
    ap.add_argument("--raw", type=Path, default=Path("raw"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--ignore-checksums", action="store_true", help="go on with vectors that differ from ours")
    ap.add_argument("--prepared", action="store_true",
                    help="the queries, the points and their exact neighbors are in --data already "
                         "(datasets/download.sh --prepared); goes with --small")
    args = ap.parse_args()
    faiss.omp_set_num_threads(args.threads)

    every = config.sizes(args.dataset)
    sizes = config.within(args.dataset, every, args.max_size, args.small)
    if not sizes:
        sys.exit(f"{args.dataset} has no size up to {args.max_size}: its smallest is {every[0]}")
    ext = config.DATASETS[args.dataset][1]
    folder = args.data / args.dataset
    sampled = args.small and config.queries(args.dataset, small=True) < config.queries(args.dataset)
    if args.prepared:
        if not args.small:
            sys.exit(f"the prepared files hold our points up to {config.small_size(args.dataset)}, the sizes of "
                     f"--small: larger sizes of {args.dataset} need its download")
        q, points = np.array(utils.read_bin(folder / f"query.{ext}")), len(utils.read_bin(folder / f"base.{ext}"))
    else:
        x, rows, q = load(args.dataset, args.raw, config.number(sizes[-1]))
        if sampled:
            q = sample(q, config.SMALL_QUERIES)
        if sizes[-1] != every[-1]:
            rows = rows[:config.number(sizes[-1])]
        points = len(rows)
        folder.mkdir(parents=True, exist_ok=True)
        utils.write_bin(folder / f"query.{ext}", q)
        utils.write_bin(folder / f"base.{ext}", x, rows)
    for size in sizes:
        print(f"{args.dataset} {size}: {config.num_points(args.dataset, size, points)} points", flush=True)
    sums = checksums(args.data, args.dataset, sizes, sampled)
    (folder / "sha256.txt").write_text("".join(f"{s}  {name}\n" for name, s in sums.items()))
    check(args.dataset, sums, args.ignore_checksums)
    gt_sizes = [s for s in config.sizes(args.dataset, config.searched(args.small)) if s in sizes]
    if args.prepared:  # the exact neighbors of the release are kept, and only the missing ones are computed
        there = [s for s in gt_sizes if whole(folder / f"gt_{s}.bin", len(q))]
        gt_sizes = [s for s in gt_sizes if s not in there]
        print(f"{args.dataset}: the exact neighbors of {len(there)} sizes are there", flush=True)
    ground_truth(args.data, args.dataset, gt_sizes, q)


if __name__ == "__main__":
    main()
