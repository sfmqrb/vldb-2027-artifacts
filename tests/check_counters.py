"""Checks an installation: the patched libraries must count the same distances as ours on a small fixed input.

Without DiskANN, as with --hnsw-only, only hnswlib is checked. hnswlib draws the layers of its points with the random
generator of the C++ library, so under another compiler its counts are near ours and not equal: that passes too."""
import sys
import tempfile

import hnswlib
import numpy as np

try:
    import diskannpy
except ImportError:
    diskannpy = None

EF_SEARCH = [10, 50, 200]
NEAR = 0.02  # as a share of our count
# the distances our installation counts: the build, then the searches with each ef_search
EXPECTED = {
    "hnswlib": [41_943_022, 406_734, 1_244_856, 3_463_218],
    "DiskANN": [62_626_202, 450_037, 1_387_020, 3_805_780],
    # searches only, the part in the exploration phase
    "hnswlib exploration": [324_539, 1_162_661, 3_381_023],
    "DiskANN exploration": [378_042, 1_315_025, 3_733_785],
}

# integers, so float32 distances are exact
rng = np.random.default_rng(0)
X = rng.integers(0, 256, (10_000, 64)).astype(np.float32)
Q = rng.integers(0, 256, (1_000, 64)).astype(np.float32)

index = hnswlib.Index("l2", 64)
index.init_index(len(X), M=16, ef_construction=200)
hnsw, hnsw_exploration = [index.add_items(X, num_threads=1)], []
for ef in EF_SEARCH:
    index.set_ef(ef)
    _, _, count, navigation, exploration = index.knn_query(Q, k=10)
    stats = index.knn_query_phase_stats(Q, k=10)[2]
    assert navigation + exploration == count
    assert (navigation, exploration) == (stats["navigation"].sum(), stats["exploration"].sum())
    assert exploration == len(stats["explore_dist_values"])
    hnsw.append(count)
    hnsw_exploration.append(exploration)

results = [("hnswlib", hnsw), ("hnswlib exploration", hnsw_exploration)]
if diskannpy:
    with tempfile.TemporaryDirectory() as folder:
        vamana = [diskannpy.build_memory_index(X, "l2", folder, graph_degree=32, complexity=100, alpha=1.2,
                                               num_threads=1)]
        vamana_exploration = []
        index = diskannpy.StaticMemoryIndex(folder, num_threads=1, initial_search_complexity=max(EF_SEARCH))
        for ef in EF_SEARCH:
            index.batch_search(Q, 10, ef, num_threads=8)
            count, exploration = index.last_distance_computations, index.last_exploration_computations
            assert index.last_navigation_computations + exploration == count
            vamana.append(count)
            vamana_exploration.append(exploration)
    results = [results[0], ("DiskANN", vamana), results[1], ("DiskANN exploration", vamana_exploration)]

failed = False
for name, counts in results:
    if counts == EXPECTED[name]:
        verdict = "ok"
    elif all(abs(count - ours) <= NEAR * ours for count, ours in zip(counts, EXPECTED[name])):
        verdict = "ok: near ours, since this C++ library draws other random layers"
    else:
        verdict, failed = f"expected {EXPECTED[name]}", True
    print(name, counts, verdict)
sys.exit(failed)
