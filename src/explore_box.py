"""Distances to the query during an HNSW search, divided by the distance to its 10th neighbor."""
import shutil

import numpy as np

import config
import hnsw
import utils

K = config.RECALL_K
BATCH = 1000  # queries of one search, so that the distances it returns stay small
PERCENTILES = (5, 25, 50, 75, 95)


def run_size(dataset, size, args):
    M, ef_construction = config.BOX_INDEX
    truth = utils.load_truth(args.data, dataset, size)
    metric, queries, dists = truth[0], truth[2].astype(np.float32), truth[4]
    folder = utils.index_dir(args.indexes, dataset, size, "hnsw", M, ef_construction)
    kept = (folder / "build_distance_comp.txt").exists()
    index, _ = hnsw.build_or_load(args.data, args.indexes, dataset, size, M, ef_construction, args.threads)
    if kept:
        # the index of the sweep, whose rows hold the ef_search that reaches the recall
        key = (dataset, size, "hnsw", str(M), str(ef_construction))
        row = utils.fixed_recall_row(args.results / "benchmark.csv", key, config.EXPLORE_BOX_RECALL)
    else:
        # an index that had to be built again is another graph than that of the sweep, with an ef_search of its own
        row = utils.target_row(hnsw, index, truth, K, config.EXPLORE_BOX_RECALL, args.threads)
    index.set_ef(int(row["ef_search"]))

    if metric == "ip":
        # hnswlib returns 1 - inner product, dists holds minus the inner product
        convert = lambda d: np.arccos(np.clip(1 - d, -1, 1))
        r = convert(1 + dists[:, K - 1])
    else:
        convert = np.sqrt
        r = convert(dists[:, K - 1])
    keep = r > 0.01 * np.median(r)  # not the queries whose 10th neighbor is at their own place, or almost

    found, entry, transition = [], [], []
    explored, filled = np.empty(int(row["exploration_comp"]), np.float32), 0
    navigation = exploration = 0
    for s in range(0, len(queries), BATCH):
        ids, _, stats = index.knn_query_phase_stats(queries[s:s + BATCH], K, num_threads=args.threads)
        found.append(ids)
        navigation += int(stats["navigation"].sum())
        exploration += int(stats["exploration"].sum())
        kept_queries, radius = keep[s:s + BATCH], r[s:s + BATCH]
        per_query = np.diff(stats["explore_dist_offsets"])
        entry.append(convert(stats["entry_dist"][kept_queries]) / radius[kept_queries])
        transition.append(convert(stats["boundary_dist"][kept_queries]) / radius[kept_queries])
        ratios = (convert(stats["explore_dist_values"][np.repeat(kept_queries, per_query)])
                  / np.repeat(radius[kept_queries], per_query[kept_queries]))
        explored[filled:filled + len(ratios)] = ratios
        filled += len(ratios)
    counts = utils.hits(truth, np.concatenate(found), K), navigation, exploration
    assert counts == (round(float(row["recall"]) * int(row["n_queries"]) * K), int(row["navigation_comp"]),
                      int(row["exploration_comp"]))

    ratios = {"entry": np.concatenate(entry), "transition": np.concatenate(transition),
              "exploration": explored[:filled]}
    return [{"dataset": dataset, "size": size, "n_points": index.get_current_count(), "quantity": name,
             "ef_search": row["ef_search"], "recall": row["recall"], "n_queries": int(keep.sum()),
             **dict(zip((f"p{p}" for p in PERCENTILES), np.percentile(x, PERCENTILES, overwrite_input=True).tolist()))}
            for name, x in ratios.items()]


def run(dataset, sizes, args):
    path = args.results / "explore_box.csv"
    for size in sizes:
        if (dataset, size) not in utils.done(path, utils.SIZE_KEY):
            utils.append_csv(path, run_size(dataset, size, args))
            print(f"explore_box: {dataset} {size}", flush=True)
            if args.delete_indexes:  # the sweep kept this index for the search above
                shutil.rmtree(utils.index_dir(args.indexes, dataset, size, "hnsw", *config.BOX_INDEX))
            utils.give_back()
