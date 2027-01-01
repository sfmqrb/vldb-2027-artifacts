"""Vamana from diskannpy, patched to count distances."""
import shutil

import config
import utils


def build(data, folder, dataset, size, M, ef_construction, threads):
    import diskannpy  # here, so that the experiments on HNSW run without DiskANN

    points = utils.base_path(data, dataset)
    base = utils.load_base(data, dataset, size)
    if len(utils.read_bin(points)) > len(base):
        points = folder / f"points{points.suffix}"
        utils.write_bin(points, base)
    count = diskannpy.build_memory_index(
        data=str(points), vector_dtype=base.dtype.type, index_directory=str(folder),
        distance_metric={"l2": "l2", "ip": "mips"}[config.DATASETS[dataset][0]],
        graph_degree=M, complexity=ef_construction, alpha=config.ALPHA, num_threads=threads)
    if points.parent == folder:
        points.unlink()
    return count


def build_or_load(data, indexes, dataset, size, M, ef_construction, threads):
    import diskannpy

    folder = utils.index_dir(indexes, dataset, size, "vamana", M, ef_construction)
    counter = folder / "build_distance_comp.txt"
    if not counter.exists():
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        counter.write_text(str(build(data, folder, dataset, size, M, ef_construction, threads)))
        utils.give_back()  # the memory of the build, before the index is loaded for the searches
    # DiskANN clears its whole scratch space for every query, so the space starts at the largest ef_search of the
    # grid and not at the largest of all. DiskANN enlarges it by itself when a search asks for more.
    index = diskannpy.StaticMemoryIndex(str(folder), num_threads=threads,
                                        initial_search_complexity=config.EF_SEARCH[-1])
    return index, int(counter.read_text())


def search(index, queries, k, ef_search, threads):
    with utils.quiet(ef_search > config.EF_SEARCH[-1]):  # DiskANN reports each enlargement, once per thread
        ids = index.batch_search(queries, k, max(k, ef_search), threads).identifiers
    return (ids, index.last_distance_computations, index.last_navigation_computations,
            index.last_exploration_computations)
