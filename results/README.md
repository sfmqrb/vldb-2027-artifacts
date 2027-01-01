# Our Measurements

These files hold the measurements behind the figures of the paper. `bash run_all.sh redraw` draws the figures from them. Every execution level writes files of the same kind to `my_results/`.

## The Files

| File | Holds | Figure | Written by |
|---|---|---|---|
| `benchmark.csv` | cost and recall of the searches on every index | 2, 3 | `src/main.py`, experiment `sweep` |
| `billion.csv` | the same on Vamana from 100K to 1B points | 4 | `src/main.py`, experiment `billion` |
| `explore_box.csv` | how far from the query a search is at its start, when its second phase begins, and during that phase | 6 | `src/main.py`, experiment `explore_box` |
| `lid.csv` | the local intrinsic dimensionality (LID) around the queries at each size | 7 | `src/main.py`, experiment `lid` |
| `fits.csv` | how well a power law and a poly-logarithm fit the curves of Figures 3 and 4 | | `plots/fits.py` |
| `lid_correlation.csv` | the correlation between the growth of LID and of the cost | | `plots/lid_correlation.py` |

## The Columns of `benchmark.csv` and `billion.csv`

A row is one index, searched with all queries at one `k` and one `ef_search`.

| Column | Meaning |
|---|---|
| `dataset`, `size` | the dataset and its number of points, rounded |
| `algorithm`, `M`, `ef_construction` | the index: `hnsw` or `vamana`, the limit of its degree, and the beam width of its build |
| `k`, `ef_search` | the neighbors asked for and the beam width of the search; an `ef_search` below `k` acts as `k` |
| `n_queries` | the number of queries |
| `recall` | the mean share of the true `k` nearest neighbors that a search returns; ties at the k-th distance count as hits |
| `distance_comp` | the distance computations of all queries together |
| `navigation_comp`, `exploration_comp` | the two parts of `distance_comp`, one for each [phase](../distance_counter/README.md) of a search |
| `build_distance_comp` | the distance computations of the build of the index; a blank is a missing value |

- The cost that the figures draw is `distance_comp` divided by `n_queries`.
- The cost at a recall target is taken at the smallest `ef_search` that reaches the target. The files hold a row for it, next to the rows of the fixed values of `ef_search`. For `k` other than 10, and at the largest fixed values of `ef_search`, some indexes have no rows.

## The Other Files

- `explore_box.csv`: for each dataset and size, three rows with the `quantity` `entry`, `transition` and `exploration`: where a search starts, where its exploration phase begins, and the points that this phase visits. `p5` to `p95` are percentiles of their distance to the query, divided by the distance from the query to its 10th nearest neighbor, at the `ef_search` that reaches 95% recall; for GloVe and Rand64 the distance is the angle. `ef_search` and `recall` are those of the search, `n_points` the points of the index, and `n_queries` the queries behind the percentiles: a query whose 10th neighbor lies at its own place, or almost, is left out.
- `lid.csv`: for each dataset and size, the mean, the median and the quartiles of the LID over the queries, computed from the `k` nearest points of a query for six values of `k`.
- `fits.csv`: for each figure and dataset, the average and the median error of each model over its curves, in percent, and the number of curves on which the power law is the better one.
