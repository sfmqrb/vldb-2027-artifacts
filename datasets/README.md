# Datasets

`run_all.sh` downloads and prepares the datasets by itself. This page explains what it does, how to do one step by hand, and how to add a dataset.

## The Eight Datasets

| Name | Vectors | Dimensions | Queries | Download |
|---|---|---|---|---|
| `sift` | 1B | 128 | 10,000 | 120 GiB |
| `deep` | 1B | 96 | 10,000 | 358 GiB |
| `wiki` | 88M | 768 | 10,000 | 251 GiB |
| `spacev` | 1B | 100 | 10,000 | 94 GiB |
| `glove` | 1.2M | 100 | 10,000 | 1 GiB |
| `gist` | 1M | 960 | 1,000 | 3 GiB |
| `openai` | 2.3M | 1,536 | 20,000 | 14 GiB |
| `rand64` | 4M, generated | 64 | 10,000 | none |

[`NOTICE.md`](NOTICE.md) names the source and the terms of each.

## The Two Steps

A dataset is ready for the experiments after two steps:

1. **Download.** `datasets/download.sh NAME` gets the files of the dataset into `raw/NAME/` and compares each with its SHA-256 in `raw.sha256`.
2. **Prepare.** `src/prepare.py NAME` writes `data/NAME/`: the points, the queries, and the exact nearest neighbors of every query at each size. It removes repeated vectors and the vectors that are in the query set, puts the points in a random order, and compares the result with `data.sha256`. A dataset of size N is the first N points of that order.

Rand64 has no download: step 2 generates it.

## Doing a Step by Hand

The commands below need the Python environment of `run_all.sh`. There are two ways to get it:

- **With Docker.** `bash run_all.sh --docker redraw` builds the image. The following opens a shell in a container, in this repository:

  ```bash
  docker run --rm -it --user $(id -u):$(id -g) -v "$PWD":/work --entrypoint bash scalability-artifacts
  source /opt/artifact/venv/bin/activate
  ```

- **Without Docker,** on Ubuntu:

  ```bash
  bash run_all.sh setup
  source venv/bin/activate
  ```

Then, from the root of the repository, one dataset:

```bash
bash datasets/download.sh glove   # step 1: writes raw/glove/
python src/prepare.py glove       # step 2: writes data/glove/
```

All eight datasets, each download deleted once its dataset is prepared:

```bash
for d in sift deep wiki spacev glove gist openai; do
    bash datasets/download.sh $d && python src/prepare.py $d && rm -r raw/$d
done
python src/prepare.py rand64
```

`python src/prepare.py NAME --max-size 10M` prepares only the sizes up to 10M points.

## Our Prepared Points, without the Downloads

The release `v1` of this repository holds the result of step 2 for a random subset of seven datasets: the queries, the points up to 1M, up to 500K for OpenAI, up to 2.7M for Wiki, and up to 10M for SIFT, DEEP and SpaceV, and the exact neighbors of the queries at every size. Of OpenAI's 20,000 queries, it holds 10,000, chosen at random. It takes 21 GiB in place of 838 GiB. The execution levels `quick` and `tour` of `run_all.sh` use it. By hand:

```bash
bash datasets/download.sh --prepared glove      # writes data/glove/, compared with prepared.sha256
python src/prepare.py glove --prepared --small  # compares the points with data.sha256
```

`--small` keeps to the sizes that the release holds.

## The Files of This Folder

| File | Holds |
|---|---|
| `download.sh` | step 1, and the download of our prepared points |
| `raw.sha256` | the SHA-256 of every downloaded file |
| `prepared.sha256` | the SHA-256 of every file of the release |
| `data.sha256` | the SHA-256 of our prepared queries, and of our points up to each size |
| `spacev_query.i8bin`, `glove_query.fbin` | our queries of SpaceV and GloVe: 10,000 points of each dataset, which step 2 leaves out of the points |
| `NOTICE.md`, `O-UDA-1.0.md` | the sources and the terms of the datasets |

A step stops at a file that differs from its checksum.

## Another Dataset

A dataset of your own takes a file of vectors, a file of queries if you have one, and two lines of code. Say it is called `mine`:

1. **The file of its vectors** goes to `raw/mine/base.fbin`. `raw/` is the folder of this repository where the downloaded datasets go, `mine/` is a folder with the name of the dataset, and `base.fbin` is the file. A `.fbin` file starts with the number of vectors and their dimensions, each as a 4-byte integer, and then holds the vectors as float32. Files of uint8 (`.u8bin`), of int8 (`.i8bin`) and `.fvecs` files work too.
2. **Its name and its sizes** go into `src/config.py`: `"mine": ("l2", "fbin")` in `DATASETS`, and `"mine": "25K 50K 100K".split()` in `SWEEP_SIZES` and in `LID_SIZES`. `"l2"` is the Euclidean distance. With `"ip"`, the inner product, the vectors have length 1.
3. **Its queries** are named in `src/prepare.py`, in `RAW`, in one of two ways:
   - With queries of your own: put them into `raw/mine/query.fbin`, a file of the same kind as `base.fbin`, and add `"mine": ("base.fbin", "query.fbin")`.
   - Without queries: add `"mine": ("base.fbin", None)`. `prepare.py` then takes 10,000 of the vectors as queries and leaves them out of the points.

Then, in the same environment as above:

```bash
python src/prepare.py mine
python src/main.py --datasets mine
for s in fig03_fixed_recall fits phases fig07_lid lid_correlation; do python plots/$s.py --results my_results --out my_figures; done
```
