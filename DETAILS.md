# In Detail

More on the artifacts of "On the Scalability of Graph-Based Vector Search". [`README.md`](README.md) has the commands that reproduce the paper.

1. [Options](#options)
2. [What Is Here](#what-is-here)
3. [Figures and Tables](#figures-and-tables)
4. [Datasets and Checksums](#datasets-and-checksums)
5. [Step by Step](#step-by-step)
6. [Our Server](#our-server)

## Options

| Option | Effect |
|---|---|
| `--docker` | runs in a container, so that the computer needs only Docker |
| `--figures N ...` | measures only what these figures need, out of 2 3 4 6 7 |
| `--datasets A B ...` | takes only these datasets: sift deep wiki spacev glove gist openai rand64 |
| `--max-size SIZE` | takes only the sizes up to SIZE, for example 1M |
| `--queries N` | takes only the first N queries of every dataset |
| `--threads N` | uses N threads in place of all cores |
| `--storage DIR` | puts the downloads, the datasets and the indexes into DIR, on another disk; an SSD is best |
| `--keep-indexes` | keeps every index, where an index is otherwise deleted after its searches |
| `--hnsw-only` | measures only the HNSW indexes: DiskANN is not built, and Figure 4 is left out |
| `--all-indexes` | builds all eight indexes of Figure 3 per size, which `tour` otherwise does not |
| `--with-paper` | with `redraw` or `full`: also compiles the paper in [`paper/`](paper) with the new figures and writes `my_paper/main.pdf`; it needs TeX Live, or `--docker` |
| `--force` | goes on although memory, disk or a checksum does not fit |

Some examples:

```bash
bash run_all.sh full --figures 4                                  # Figure 4
bash run_all.sh --docker full --figures 7 --datasets glove gist   # Figure 7 for two datasets, in Docker
bash run_all.sh full --datasets wiki openai --max-size 10M        # Wiki and OpenAI from their sources, up to 10M points
bash run_all.sh tour --max-size 1M                                # the tour, with no dataset beyond 1M points
bash run_all.sh tour --max-size 1M --all-indexes                  # the same with all eight indexes of Figure 3
bash run_all.sh tour --hnsw-only                                  # the tour without DiskANN
bash run_all.sh --docker redraw --with-paper                      # the figures from our measurements, and the paper with them
```

`quick` and `tour` take their points from our release, which reaches 1M points, 500K for OpenAI, 2.7M for Wiki, and 10M for SIFT, DEEP and SpaceV. Of OpenAI's 20,000 queries, they use 10,000, chosen at random. Larger sizes and Figure 4 need `full`.

A results folder holds the measurements of one kind of run: those of `full`, or those of `quick` and `tour`, with one number of queries. If `my_results/` holds another kind, `run_all.sh` stops at once and asks to move it away. A dataset in `data/` likewise comes either from our release or from its source: `full` replaces the points of the release by the dataset from its source, and `quick` and `tour` stop at a dataset that `full` prepared. A download is deleted once its dataset is prepared.

The paper is compiled from all of its measurements or not at all. `--with-paper` therefore goes only with `redraw`, which draws from our measurements, and with `full` without an option that leaves measurements out (`--datasets`, `--figures`, `--max-size`, `--queries`, `--hnsw-only`, `--force`). After `full`, it also checks that `my_results/` holds every measurement that `results/` holds, and stops if one is missing. The measurements of `quick` and `tour` thus never reach the paper.

At the execution level `full`, the figures need:

| Figures | Download | Disk | Memory |
|---|---|---|---|
| 2, 3 | 838 GiB | 1,142 GiB | 325 GiB |
| 4 | 570 GiB | 1,059 GiB | 609 GiB |
| 6 | 838 GiB | 1,689 GiB | 325 GiB |
| 7 | 838 GiB | 1,006 GiB | 24 GiB |

The memory is that of a run with 96 threads, and of `quick` with 16: it grows with the number of threads. Before a run starts, `run_all.sh` compares the memory and the disk that it needs with what is free, and stops if they do not suffice. `python src/needs.py` prints these numbers for this computer and for any choice of `--datasets`, `--max-size`, `--figures` and `--threads`.

## What Is Here

```
run_all.sh         everything in one script
paper/             the paper: its LaTeX source and its PDF
Dockerfile         the container of run_all.sh --docker
results/           our measurements
figures/           our figures, shown in its README, and numbers.txt with what the plot scripts print
plots/             the scripts for the figures and tables
src/               the experiments, with their settings in config.py
datasets/          download.sh, our queries of two datasets, the checksums, and the sources and terms of the datasets
distance_counter/  patches that count distance computations in hnswlib and DiskANN
tests/             compares the counts of the patched libraries with ours on a small input
```

## Figures and Tables

| Paper | Script in `plots/` | Data in `results/` | Experiment |
|---|---|---|---|
| Figure 2 | `fig02_fixed_setup.py` | `benchmark.csv` | `sweep` |
| Figure 3 | `fig03_fixed_recall.py` | `benchmark.csv` | `sweep` |
| Figure 4 | `fig04_billion.py` | `billion.csv` | `billion` |
| Figure 6 | `fig06_explore_box.py` | `explore_box.csv` | `explore_box` |
| Figure 7, LID in Table 2 | `fig07_lid.py` | `lid.csv` | `lid` |
| Fits of the power law and the poly-logarithm (`fits.csv`) | `fits.py` | `benchmark.csv`, `billion.csv` | |
| Exploration share in Section 4 | `phases.py` | `benchmark.csv`, `billion.csv` | |
| Correlation of LID and cost growth (`lid_correlation.csv`) | `lid_correlation.py` | `benchmark.csv`, `lid.csv` | |

The paper draws Figures 2 and 6 for SIFT, DEEP and GloVe. `full` measures them on all eight datasets, and it and `redraw` also draw them with all datasets, into the subfolder `full/` of the figures. [`figures/README.md`](figures/README.md) shows all our figures. What the scripts print is in `figures/numbers.txt`, and [`results/README.md`](results/README.md) explains the columns of the data. The figures use Times New Roman, and come out in a font of the same widths without it. The Docker image installs it with Microsoft's core fonts, and accepts their licence terms for that.

## Datasets and Checksums

- [`datasets/README.md`](datasets/README.md) has the commands for one dataset and for a dataset of your own, and [`datasets/NOTICE.md`](datasets/NOTICE.md) the source and the terms of each.
- `datasets/raw.sha256` holds the SHA-256 of the files of every download, and `datasets/prepared.sha256` that of every file of the release. `download.sh` compares each file with it.
- `datasets/data.sha256` holds the SHA-256 of our prepared queries and of our points up to each size. `prepare.py` compares its output with it, and writes the checksums of a run to `data/DATASET/sha256.txt`.
- A run stops at a file that differs. `--force` goes on.

## Step by Step

`run_all.sh` runs four steps, and each of them also runs by hand. They need the Python environment of the script:

- With Docker, a shell in the container: `docker run --rm -it --user $(id -u):$(id -g) -v "$PWD":/work --entrypoint bash scalability-artifacts`, then `source /opt/artifact/venv/bin/activate`. `bash run_all.sh --docker redraw` builds the image.
- Without Docker, on Ubuntu: `bash run_all.sh setup`, which installs the Python packages and builds hnswlib and DiskANN with [our patches](distance_counter/README.md), then `source venv/bin/activate`.

```bash
bash datasets/download.sh glove            # 1. downloads GloVe into raw/glove/
python src/prepare.py glove                # 2. writes its points, queries and exact neighbors to data/glove/
python src/main.py --datasets glove --sizes 150K --threads 16      # 3. builds and searches the indexes
python plots/fig03_fixed_recall.py --results my_results --out my_figures   # 4. draws Figure 3
```

[`datasets/README.md`](datasets/README.md) explains the first two steps.

`main.py` writes to `my_results/` and skips what is already there. `--datasets`, `--sizes`, `--max-size` and `--experiments` run a part of the experiments, and `--delete-indexes` deletes an index after its searches.

## Our Server

| | |
|---|---|
| Processor | AMD EPYC 9654, 96 cores, 192 threads |
| Memory | 755 GiB |
| Disk | two 7 TB NVMe SSDs |
| System | Ubuntu 24.04.5, Linux 6.8, GCC 13.3, Intel MKL 2020.4 |
| Python | 3.11.15 with numpy 1.26.4 and faiss-cpu 1.16.1 |
| Libraries | hnswlib 0.9.0 at d9b3608, DiskANN (diskannpy 0.7.1) at f198a8a |
