"""Builds the indexes and runs the experiments of the paper.

    python src/main.py --datasets glove
"""
import argparse
import shutil
import sys
from pathlib import Path

import config
import explore_box
import hnsw
import lid
import utils
import vamana

LIBRARIES = {"hnsw": hnsw, "vamana": vamana}


def run_index(dataset, size, algorithm, M, ef_construction, ks, args):
    library = LIBRARIES[algorithm]
    truth = utils.load_truth(args.data, dataset, size)
    index, build_distance_comp = library.build_or_load(
        args.data, args.indexes, dataset, size, M, ef_construction, args.threads)
    return [{"dataset": dataset, "size": size, "algorithm": algorithm, "M": M, "ef_construction": ef_construction,
             **row, "build_distance_comp": build_distance_comp}
            for row in utils.search_rows(library, index, truth, ks, args.threads, ks)]


def run_indexes(name, path, dataset, jobs, ks, args):
    written = utils.done(path, utils.INDEX_KEY)
    for size, algorithm, M, ef_construction in jobs:
        if (dataset, size, algorithm, str(M), str(ef_construction)) in written:
            continue
        utils.append_csv(path, run_index(dataset, size, algorithm, M, ef_construction, ks, args))
        print(f"{name}: {dataset} {size} {algorithm} M={M} ef_construction={ef_construction}", flush=True)
        # explore_box searches it again, and deletes it then
        needed = ((algorithm, M, ef_construction) == ("hnsw", *config.BOX_INDEX)
                  and "explore_box" in args.experiments and size in config.box_sizes(dataset, args.small))
        if args.delete_indexes and not needed:
            shutil.rmtree(utils.index_dir(args.indexes, dataset, size, algorithm, M, ef_construction))
        utils.give_back()


def sweep(dataset, sizes, args):
    grid = config.grid(args.hnsw_only, args.tour_indexes)
    jobs = [(size, *index) for size in sizes for index in grid]
    run_indexes("sweep", args.results / "benchmark.csv", dataset, jobs, config.K, args)


def billion(dataset, sizes, args):
    jobs = [(size, "vamana", *config.BILLION_INDEX) for size in sizes]
    run_indexes("billion", args.results / "billion.csv", dataset, jobs, [config.RECALL_K], args)


RUN = {"sweep": sweep, "explore_box": explore_box.run, "lid": lid.run, "billion": billion}


def one_query_set(args, datasets):
    """Ends the run if the results hold measurements of a dataset with another number of queries than this run uses:
    the rows of its indexes would then come from two sets of queries."""
    for name in ("benchmark.csv", "billion.csv"):
        for dataset, had in sorted(utils.done(args.results / name, ["dataset", "n_queries"])):
            if dataset not in datasets:
                continue
            now = len(utils.load_queries(args.data, dataset))
            if int(had) != now:
                sys.exit(f"{args.results.name}/{name} holds measurements of {dataset} with {had} queries, and this run "
                         f"uses {now}: move {args.results.name}/ away")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=config.DATASETS, help="default: every dataset in data/")
    ap.add_argument("--sizes", nargs="+", help="size labels as in config.py, default: all")
    ap.add_argument("--max-size", metavar="SIZE", help="only sizes up to SIZE, e.g. 10M")
    ap.add_argument("--small", action="store_true",
                    help="only the sizes and the experiments of the execution levels quick and tour")
    ap.add_argument("--queries", type=int, metavar="N", help="only the first N queries of every dataset")
    ap.add_argument("--experiments", nargs="+", choices=config.EXPERIMENTS, default=list(config.EXPERIMENTS))
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--indexes", type=Path, default=Path("indexes"))
    ap.add_argument("--results", type=Path, default=Path("my_results"))
    ap.add_argument("--tour-indexes", action="store_true",
                    help="the sweep builds one HNSW and one Vamana index per size, those of the execution level tour")
    ap.add_argument("--hnsw-only", action="store_true", help="without the indexes and the experiments on Vamana")
    ap.add_argument("--delete-indexes", action="store_true",
                    help="delete an index once its rows are written, except those of Figure 6")
    args = ap.parse_args()
    utils.QUERIES = args.queries

    datasets = args.datasets or [d for d in config.DATASETS if (args.data / d).is_dir()]
    one_query_set(args, datasets)
    chosen = [e for e in config.EXPERIMENTS if e in args.experiments]  # in the order in which they build on each other
    for dataset in datasets:
        n = len(utils.read_bin(utils.base_path(args.data, dataset)))
        for name in config.experiments(args.small, args.hnsw_only, chosen):
            sizes = [s for s in config.experiment_sizes(name, dataset, args.small) if not args.sizes or s in args.sizes]
            sizes = config.within(dataset, sizes, args.max_size, args.small)
            fit = [s for s in sizes if config.num_points(dataset, s, n)]
            if len(fit) < len(sizes):
                print(f"{name}: {dataset} {' '.join(sizes[len(fit):])} skipped, the base has only {n} points")
            if fit:
                RUN[name](dataset, fit, args)
                utils.give_back()


if __name__ == "__main__":
    main()
