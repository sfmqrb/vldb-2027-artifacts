"""HNSW from hnswlib, patched to count distances."""
import shutil

import hnswlib
import numpy as np

import config
import utils


def build_or_load(data, indexes, dataset, size, M, ef_construction, threads):
    folder = utils.index_dir(indexes, dataset, size, "hnsw", M, ef_construction)
    counter = folder / "build_distance_comp.txt"
    base = utils.load_base(data, dataset, size)
    index = hnswlib.Index(space=config.DATASETS[dataset][0], dim=base.shape[1])
    if counter.exists():
        index.load_index(str(folder / "index.bin"))
        return index, int(counter.read_text())

    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    index.init_index(max_elements=len(base), M=M, ef_construction=ef_construction)
    count = 0
    for s in range(0, len(base), utils.CHUNK):
        count += index.add_items(base[s:s + utils.CHUNK].astype(np.float32), num_threads=threads)
    index.save_index(str(folder / "index.bin"))
    counter.write_text(str(count))
    return index, count


def search(index, queries, k, ef_search, threads):
    index.set_ef(ef_search)
    ids, _, distance_comp, navigation_comp, exploration_comp = index.knn_query(
        queries.astype(np.float32), k, num_threads=threads)
    return ids, distance_comp, navigation_comp, exploration_comp
