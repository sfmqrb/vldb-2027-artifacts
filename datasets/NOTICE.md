# Sources and Terms of the Datasets

The release `v1` of this repository holds random subsets of seven datasets, of 500K to 10M points, with the queries that we use and their exact neighbors, as `prepare.py` writes them, and this folder holds the queries that we use for SpaceV and GloVe. They are parts of the datasets below and remain under the terms of their sources. The license of this repository covers its code and its measurements, not these files.

| Dataset | Source | Terms |
|---|---|---|
| SIFT | ANN_SIFT1B (BIGANN) of the [TEXMEX corpus](http://corpus-texmex.irisa.fr/) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| GIST | ANN_GIST1M of the [TEXMEX corpus](http://corpus-texmex.irisa.fr/) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| DEEP | Deep1B of Babenko and Lempitsky, as published by [Yandex Research](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SpaceV | [SPACEV1B](https://github.com/microsoft/SPTAG/tree/main/datasets/SPACEV1B), released by Microsoft from SpaceV, Bing web vector search | O-UDA 1.0, in [`O-UDA-1.0.md`](O-UDA-1.0.md) |
| GloVe | glove.2024.wikigiga.100d of [GloVe](https://nlp.stanford.edu/projects/glove/), Stanford NLP | [PDDL 1.0](https://opendatacommons.org/licenses/pddl/1-0/) |
| Wiki | [wiki_all](https://docs.nvidia.com/cuvs/user-guide/benchmarking-guide/cu-vs-bench-tool/wiki-all-dataset) of RAPIDS: embeddings of Wikipedia texts | none stated for the vectors; half of their texts are under CC BY-NC-SA 4.0, as RAPIDS reports, so our part is offered under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial, share-alike |
| OpenAI | OpenAI-ArXiv of [big-ann-benchmarks](https://github.com/harsha-simhadri/big-ann-benchmarks): embeddings of arXiv abstracts | none stated for the vectors; the arXiv metadata is under CC0 1.0 |

The points are a random part of each dataset, without duplicates and without copies of the queries. The queries are those of the datasets; for SpaceV and GloVe they are points taken out of the base.

## References

- SIFT: H. Jégou, R. Tavenard, M. Douze, L. Amsaleg. Searching in one billion vectors: re-rank with source coding. ICASSP 2011.
- GIST: H. Jégou, M. Douze, C. Schmid. Product quantization for nearest neighbor search. IEEE TPAMI 2011.
- DEEP: A. Babenko, V. Lempitsky. Efficient indexing of billion-scale datasets of deep descriptors. CVPR 2016.
- GloVe: J. Pennington, R. Socher, C. D. Manning. GloVe: Global vectors for word representation. EMNLP 2014.
