# On the Scalability of Graph-Based Vector Search

[![test](https://github.com/sfmqrb/vldb-2027-artifacts/actions/workflows/test.yml/badge.svg)](https://github.com/sfmqrb/vldb-2027-artifacts/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Graph-based indexes such as HNSW and Vamana underpin approximate nearest neighbor search in vector databases. Their search cost is widely believed to grow poly-logarithmically with the dataset size N. The paper measures how this cost grows at fixed recall for both indexes on eight datasets of up to one billion vectors, and finds a sublinear power law: the cost grows proportionally to N^c with 0 < c < 1. This repository holds the code, the measurements and the figures of the paper, and one script that reproduces them.

1. [Reproducing the Paper](#reproducing-the-paper)
2. [The Three Execution Levels](#the-three-execution-levels)
3. [More Information](#more-information)
4. [License](#license)

## Reproducing the Paper

The figures from our measurements:

```bash
bash run_all.sh --docker redraw   # generates figures & stats of the paper, 30 secs
```

The figures from new measurements, at three execution levels:

```bash
bash run_all.sh --docker quick    # 2 small datasets, 5 minutes
bash run_all.sh --docker tour     # all 8 datasets at smaller sizes, about 4 hours
bash run_all.sh --docker full     # everything, as in the paper, about 11 days
```

- `bash run_all.sh EXECUTION_LEVEL` does everything, from the datasets to the figures.
- The figures go to `my_figures/`, the measurements to `my_results/`, all output to `run_all.log`.
- With `--with-paper`, `redraw` and `full` also compile the paper in [`paper/`](paper) with the new figures, into `my_paper/`.
- We recommend `--docker`, which makes a run portable. Its image takes 4 minutes to build and 3.4 GB of storage.
- Without `--docker`, the script installs what is missing (e.g., g++, git, aria2, libmkl-full-dev, etc.).

| Runs on | With `--docker` | Without `--docker` |
|---|---|---|
| `redraw` | Linux, macOS | Linux, macOS |
| the execution levels\* | Linux, macOS (x86-64) | Ubuntu (x86-64) |
| the same with `--hnsw-only` | Linux, macOS | any Linux |

<sub>\* DiskANN's original codebase relies on Intel MKL and AVX2, both of which need an x86-64 processor, and its build is written with Ubuntu in mind. `--hnsw-only` leaves DiskANN out, so it also measures on other Linux systems and on a Mac with an ARM processor.</sub>

## The Three Execution Levels

The three execution levels measure first and then draw the corresponding figures:

| Execution level | Measures | Download | Disk | Memory | Time |
|---|---|---|---|---|---|
| `quick` | 2 datasets up to 150K points | 1 GiB | 1 GiB | 5 GiB | 5 min (typical desktop) |
| `tour` | 8 datasets up to 10M points, two indexes per size | 21 GiB | 41 GiB | 17 GiB | about 4 h |
| `full` | everything | 838 GiB | 1,689 GiB | 609 GiB | about 11 days |

- `quick` benchmarks GloVe and Rand64 at their three smallest sizes (up to 150K points) using 1,000 queries. It generates Figures 2, 3, 6, and 7.
- `tour` benchmarks SIFT, DEEP, and SpaceV up to 10M points, Wiki up to 5M, GloVe, GIST, and Rand64 up to 1M, and OpenAI up to 500K. These sizes are chosen to cap the run time while still showing the trends reported in the paper. At each size, it builds both HNSW and Vamana with `M = 32` and `ef_construction = 200`. It generates Figures 2, 6, and 7, plus two of Figure 3’s eight columns.
- `full` benchmarks all sizes and configurations (up to 1B points) and generates all figures of the paper's experiments.

> [!NOTE]
> - **Dataset sizes.** The `quick` and `tour` plots end at smaller dataset sizes than those in the paper. For SIFT, DEEP, Wiki, and SpaceV, they also start earlier. `tour` ranges from about 100K to 10M points in 2× increments, whereas the paper starts at about 1M.
> - **Costs.** Measured costs may differ from ours by a few percent, and for single indexes by more than 10% at the highest recall targets, because parallel index construction is nondeterministic.
> - **Data.** To save time, `quick` and `tour` use dataset subsets from our [v1](https://github.com/sfmqrb/vldb-2027-artifacts/releases/tag/v1) release. Only `full` downloads datasets from their original sources.
> - **Storage.** Each index is deleted after its searches finish to limit disk usage. Use `--keep-indexes` to retain all indexes.
> - **Restarting.** Rerun the same command to resume. It skips completed library builds, prepared datasets, and measurements already in `my_results/`.

## More Information

`bash run_all.sh --help` lists the options.

[`DETAILS.md`](DETAILS.md) explains the options with examples, and describes what each figure needs, what is in this repository, the script and the data behind each figure and table, the checksums, the steps of `run_all.sh` by hand, and the server that we measured on.

## License

Apache License 2.0, see [LICENSE](LICENSE).
