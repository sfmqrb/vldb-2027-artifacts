"""Download, disk and memory that the experiments need, from the sizes in config.py.

    python src/needs.py                                         everything
    python src/needs.py --datasets glove rand64 --max-size 150K
    python src/needs.py --figures 4                             only Figure 4
"""
import argparse
import math
import os
from pathlib import Path

import config

GIB = 2**30
# dimensions, bytes per value, vectors in the download
SHAPE = {
    "sift": (128, 1, 1_000_000_000),
    "deep": (96, 4, 1_000_000_000),
    "wiki": (768, 4, 87_555_327),
    "spacev": (100, 1, 1_000_000_000),
    "glove": (100, 4, 1_291_147),
    "rand64": (64, 4, 0),
    "gist": (960, 4, 1_000_000),
    "openai": (1536, 4, 2_321_096),
}
# bytes of the download, and the most that datasets/download.sh has on disk at one time
RAW = {
    "sift": (128_001_280_016, 128_001_280_016),
    "deep": (384_003_840_016, 384_003_840_016),
    "wiki": (269_024_696_320, 298_015_725_568),
    "spacev": (100_000_000_008, 100_000_000_008),
    "glove": (581_925_049, 2_266_889_476),
    "rand64": (0, 0),
    "gist": (2_740_172_684, 6_588_016_684),
    "openai": (14_383_693_840, 14_383_693_840),
}
# the datasets of which the release of this repository holds a subset, with its queries and their exact neighbors
LISTED = (Path(__file__).resolve().parent.parent / "datasets" / "prepared.sha256").read_text().splitlines()
PREPARED = {line.split()[1].split("/")[0] for line in LISTED if line.strip()}
PART = 2**30  # the largest file of the release
CHUNK = 1_000_000  # as in utils.py
BLOCK = 2**27  # as in prepare.py and lid.py
# bytes that an index holds in memory for every point, next to its vector and its neighbors
HNSW_POINT = 112  # hnswlib: a lock, a label with its entry in the table of labels, the layer, the lists above layer 0
HNSW_THREAD = 2  # hnswlib: for every thread, a mark per point that the thread has visited
VAMANA_POINT = 88  # DiskANN while it builds: a lock, the list of neighbors as an allocation of its own, the order
VAMANA_SLACK = 1.3 * 1.05  # DiskANN reserves this many times the degree for every point while it builds
THREAD = 2**25  # freed memory that the C library keeps for every thread, and does not return to the system
# A file system may set room aside ahead of a large file while it is written, and release it when the file is closed:
# this share of the largest index, up to AHEAD_MOST.
AHEAD = 0.25
AHEAD_MOST = 8 * GIB


def points(dataset, size, rows):
    return min(config.number(size), rows or config.number(size))


def hnsw_bytes(n, dim, M):
    return n * (4 * dim + 8 * M + 20)


def vamana_bytes(n, dim, item, M):
    return n * (dim * item + 4 * M + 4)


def hnsw_memory(n, dim, M, threads):
    """The index while it is built: its points as float32, and a block of points that is being added."""
    return n * (4 * dim + 8 * M + HNSW_POINT + HNSW_THREAD * threads) + min(n, CHUNK) * dim * 4


def vamana_memory(n, dim, item, M):
    """The index while it is built: DiskANN pads every vector to a multiple of 8 values."""
    return n * (math.ceil(dim / 8) * 8 * item + 4 * math.ceil(VAMANA_SLACK * M) + VAMANA_POINT)


def needs(dataset, max_size, keep_indexes, grid, experiments, threads, asked=None, small=False, prepared=False):
    """Bytes of download, disk while preparing, disk afterwards, and memory. asked: main.py --queries.
    small: the sizes of the execution levels quick and tour. prepared: the points come from the release where it has
    them, and from the download of the dataset otherwise."""
    dim, item, rows = SHAPE[dataset]
    sizes = config.within(dataset, config.sizes(dataset), max_size, small)
    fits = lambda s: s in sizes
    if not sizes:
        raise SystemExit(f"{dataset} has no size up to {max_size}: its smallest is {config.sizes(dataset)[0]}")
    queries = config.queries(dataset, small)
    largest = points(dataset, sizes[-1], rows)
    # without a largest size, prepare.py writes every vector of the download
    written = rows if rows and sizes[-1] == config.sizes(dataset)[-1] else largest
    truth = 12 * queries * config.NEIGHBORS  # the exact neighbors of the queries at one size
    data = (written + queries) * dim * item + truth * sum(
        s in sizes for s in config.sizes(dataset, config.searched(small)))

    # the release holds the points up to the largest size of the dataset at the execution levels quick and tour
    held = 0
    if prepared and dataset in PREPARED:
        held = points(dataset, config.within(dataset, config.sizes(dataset), small=True)[-1], rows)
    in_base = held or written  # the points of the base file

    # indexes: all of them, or the largest one and those that the sweep keeps until the explore box has searched them
    indexes, largest_index, memory = 0, 0, 0
    box = [s for s in config.box_sizes(dataset, small) if fits(s)] if "explore_box" in experiments else []
    jobs = []
    if "sweep" in experiments:
        jobs += [(s, a, M) for s in config.SWEEP_SIZES.get(dataset, []) for a, M, _ in grid]
    else:
        jobs += [(s, "hnsw", config.BOX_INDEX[0]) for s in box]
    if "billion" in experiments:
        jobs += [(s, "vamana", config.BILLION_INDEX[0]) for s in config.BILLION_SIZES.get(dataset, [])]
    for size, algorithm, M in jobs:
        if not fits(size):
            continue
        n = points(dataset, size, rows)
        if algorithm == "hnsw":
            index = hnsw_bytes(n, dim, M)
            memory = max(memory, hnsw_memory(n, dim, M, threads))
        else:
            index = vamana_bytes(n, dim, item, M)
            memory = max(memory, vamana_memory(n, dim, item, M))
            index += n * dim * item * (n < in_base)  # vamana.py copies the points of a size below that of the base
        indexes += index
        largest_index = max(largest_index, index)
    kept = sum(hnsw_bytes(points(dataset, s, rows), dim, config.BOX_INDEX[0]) for s in box)

    # prepare.py at its largest: the hashes of all vectors and their order, while they are sorted; or, next to the
    # rows that are left, the blocks that the threads of not_a_copy hold as float64 or its copies of one block as
    # float32; or a block of CHUNK vectors, while the base is written
    block = BLOCK // dim
    prepare = max(20 * rows, 9 * rows + max(min(rows, 4 * block) * dim * (8 + item), 20 * min(rows, block) * dim),
                  8 * rows + min(written, CHUNK) * dim * item)
    if dataset == "glove":
        prepare += rows * dim * item  # its vectors are read into memory
    if dataset == "rand64":
        prepare = 12 * largest * dim
    if held:  # prepare.py only reads the points of the release, for their checksums
        prepare = min(held, CHUNK) * dim * item
    truth_memory = min(largest, CHUNK) * dim * 4 + queries * config.NEIGHBORS * 48

    # lid.py: the squared distances from every query to its nearest LID_K[-1] points, and the arrays of that size
    # that the LID is computed in at the end of a size; before that, the blocks of points and of products with them
    asked = min(queries, asked or queries)
    step = min(largest, CHUNK // 10)
    near, x, qx = asked * config.LID_K[-1] * 8, step * dim * 8, min(asked, BLOCK // step) * step * 8
    lid = asked * dim * 8 + near + max(3.125 * near + x + qx, 2 * x + 2 * qx)
    memory = max(memory, prepare, truth_memory, lid * ("lid" in experiments)) + threads * THREAD + 2 * GIB

    download, raw = RAW[dataset]
    if held:
        # all points of the release are downloaded, in parts that are joined one by one, and the exact neighbors at
        # all of its sizes
        truths = truth * len(config.within(dataset, config.sizes(dataset, config.searched(small)), small=True))
        download = (held + queries) * dim * item + truths
        data = (held + queries) * dim * item + truths
        raw = min(held * dim * item, PART)
    return {"sizes": sizes, "download": download, "preparing": raw + data, "data": data,
            "indexes": indexes if keep_indexes else kept + largest_index, "largest": largest_index, "memory": memory}


def ahead(index):
    return min(AHEAD * index, AHEAD_MOST)


def total(datasets, max_size, keep_indexes, grid, experiments, threads, asked=None, small=False, prepared=False):
    """Per dataset, and for all of them: datasets are prepared one after another, then the experiments run."""
    each = {d: needs(d, max_size, keep_indexes, grid, experiments, threads, asked, small, prepared)
            for d in datasets}
    disk, data = 0, 0
    for n in each.values():
        disk = max(disk, data + n["preparing"])
        data += n["data"]
    if keep_indexes:
        disk = max(disk, data + sum(n["indexes"] for n in each.values()))
    else:
        # the indexes of one dataset at a time
        disk = max(disk, data + max(n["indexes"] for n in each.values()))
    disk += ahead(max(n["largest"] for n in each.values()))
    return each, {"download": sum(n["download"] for n in each.values()), "disk": disk,
                  "memory": max(n["memory"] for n in each.values())}


def gib(b):
    return math.ceil(b / GIB)


def cores():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=SHAPE, default=list(SHAPE))
    ap.add_argument("--max-size", metavar="SIZE", help="only sizes up to SIZE, e.g. 10M")
    ap.add_argument("--figures", nargs="+", type=int, choices=config.FIGURES, metavar="N",
                    help="only the experiments and datasets of these figures, e.g. 4 7")
    ap.add_argument("--queries", type=int, metavar="N", help="only the first N queries of every dataset")
    ap.add_argument("--threads", type=int, metavar="N", default=cores(),
                    help="the threads of the run, with which the memory of HNSW grows; default: all cores")
    ap.add_argument("--keep-indexes", action="store_true", help="every index stays on disk")
    ap.add_argument("--small", action="store_true",
                    help="only the sizes and the experiments of the execution levels quick and tour")
    ap.add_argument("--prepared", action="store_true",
                    help="our points from the release of this repository, in place of the downloads of the "
                         "datasets; goes with --small")
    ap.add_argument("--tour-indexes", action="store_true",
                    help="the sweep builds one HNSW and one Vamana index per size, those of the execution level tour")
    ap.add_argument("--hnsw-only", action="store_true", help="without the indexes and the experiments on Vamana")
    ap.add_argument("--shell", action="store_true",
                    help="three lines: download, disk and memory in GiB; the datasets; the experiments")
    args = ap.parse_args()

    grid = config.grid(args.hnsw_only, args.tour_indexes)
    experiments, datasets = list(config.EXPERIMENTS), args.datasets
    if args.figures:
        wanted = [e for f in args.figures for e in config.FIGURES[f]]
        experiments = [e for e in experiments if e in wanted]
        used = {d for f in args.figures for d in config.DATASETS
                if config.experiment_sizes(config.FIGURES[f][-1], d, args.small)}
        datasets = [d for d in datasets if d in used]
        if not datasets:
            raise SystemExit(f"none of these datasets is in the chosen figures, which use {' '.join(sorted(used))}")
        at_full = [f for f in args.figures if args.small and not config.experiments(True, among=config.FIGURES[f])]
        if at_full:
            raise SystemExit(f"only the execution level full measures Figure {at_full[0]}: "
                             f"bash run_all.sh full --figures {at_full[0]}")
    experiments = config.experiments(args.small, args.hnsw_only, experiments)
    if not experiments:
        raise SystemExit("--hnsw-only leaves nothing of these figures: Figure 4 is on Vamana")
    if args.prepared and not args.small:
        raise SystemExit("--prepared goes with --small: the release holds the sizes of the execution levels quick and "
                         "tour")
    largest = max((config.small_size(d) for d in datasets), key=config.number)
    if args.small and args.max_size and config.number(args.max_size) > config.number(largest):
        raise SystemExit(f"--max-size {args.max_size}: the execution levels quick and tour end at {largest} points, "
                         f"and bash run_all.sh full --max-size {args.max_size} measures larger sizes")
    each, all_ = total(datasets, args.max_size, args.keep_indexes, grid, experiments, args.threads, args.queries,
                       args.small, args.prepared)
    if args.shell:
        print(gib(all_["download"]), gib(all_["disk"]), gib(all_["memory"]))
        print(*datasets)
        print(*experiments)
        return
    print(f"{'dataset':8} {'sizes':>17} {'download':>9} {'disk':>9} {'memory':>9}   GiB")
    for d, n in each.items():
        span = n["sizes"][0] + " to " + n["sizes"][-1]
        disk = max(n["preparing"], n["data"] + n["indexes"]) + ahead(n["largest"])
        print(f"{d:8} {span:>17} {gib(n['download']):9} {gib(disk):9} {gib(n['memory']):9}")
    print(f"{'all':8} {'':>17} {gib(all_['download']):9} {gib(all_['disk']):9} {gib(all_['memory']):9}")


if __name__ == "__main__":
    main()
