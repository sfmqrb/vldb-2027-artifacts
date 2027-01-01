# Distance Counters for hnswlib and DiskANN

The paper measures the cost of a search as the number of distances that it computes. hnswlib and DiskANN do not report this number, so the two patches of this folder make them count. `run_all.sh` builds both patched libraries by itself. This page explains what the patches change, what the libraries then return, and how to build them by hand. hnswlib is under the Apache License 2.0 and DiskANN under the MIT License; the patches carry lines of both.

## What the Patches Change

- `hnswlib.patch` is for hnswlib 0.9.0, and `diskann.patch` for DiskANN (diskannpy 0.7.1).
- Both libraries count the distances of a build and of a search, in total and in each of the two phases of a search.
- The graphs that they build and the neighbors that they find stay the same.
- `hnswlib.patch` also adds the call `knn_query_phase_stats`, which Figure 6 uses.
- Every thread counts its own distances and adds them to the total once per inserted point, per query or per pruning step. A counter that all threads write to at every distance would slow the build down on many cores.

## The Two Phases of a Search

The exploration phase starts with the first expansion on the base graph (layer 0 of HNSW) that gets no closer to the query. Everything before it is the navigation phase.

## What the Patched Libraries Return

| Call | Returns |
|---|---|
| hnswlib: `count = index.add_items(X)` | all distances of the build |
| hnswlib: `labels, distances, count, navigation, exploration = index.knn_query(Q, k)` | all distances of the searches, then those of each phase |
| DiskANN: `count = diskannpy.build_memory_index(...)` | all distances of the build |
| DiskANN: `index.batch_search(...)`, then `index.last_distance_computations`, `index.last_navigation_computations` and `index.last_exploration_computations` | the same three numbers |

## Building Them

- **With Docker**, there is nothing to build: the image of `bash run_all.sh --docker EXECUTION_LEVEL` holds both libraries, and hnswlib alone on a processor without AVX2. The following runs the check of the counters in it:

  ```bash
  docker run --rm --user $(id -u):$(id -g) -v "$PWD":/work --entrypoint bash scalability-artifacts \
      -c "source /opt/artifact/venv/bin/activate && python tests/check_counters.py"
  ```

- **Without Docker,** on Ubuntu, `bash run_all.sh setup` builds both libraries into `venv/` and runs the check.

- **By hand,** on Ubuntu with an AVX2 processor, from the root of the repository, in a venv with Python 3.11 or 3.12:

  ```bash
  sudo apt install git g++ libaio-dev libboost-program-options-dev libmkl-full-dev libomp-dev
  git clone https://github.com/nmslib/hnswlib
  git -C hnswlib checkout d9b3608c83d83b46c96e25088cb1d729b29dcfe9
  git -C hnswlib apply ../distance_counter/hnswlib.patch
  git clone https://github.com/microsoft/DiskANN
  git -C DiskANN checkout f198a8a56fa793c8a7fba11a0db1e41227d7096f
  git -C DiskANN apply ../distance_counter/diskann.patch
  pip install numpy==1.26.4 pybind11==2.13.6 cmake==4.5.1 ninja==1.13.2 setuptools==79.0.1 wheel==0.48.0
  pip install --no-build-isolation ./hnswlib
  pip install --no-build-isolation --no-deps ./DiskANN
  python tests/check_counters.py
  ```

`tests/check_counters.py` builds small indexes and prints `ok` for every count that matches ours. Under another compiler, hnswlib draws other random layers, so its counts come out near ours and not equal; the check accepts that.

If importing a library fails with `GLIBCXX` or `__cxa_call_terminate` under a conda Python, `export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` helps.
