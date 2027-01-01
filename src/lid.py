"""LID of all queries at every size."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
import utils


def lid(d):
    """LID of every row of ascending distances, without the zeros."""
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(d[:, :-1] / d[:, -1:])
        used = np.isfinite(logs)
        return -used.sum(1) / np.where(used, logs, 0).sum(1)


def run(dataset, sizes, args):
    path = args.results / "lid.csv"
    written = utils.done(path, utils.SIZE_KEY)
    sizes = [s for s in sizes if (dataset, s) not in written]
    if not sizes:
        return

    q = utils.load_queries(args.data, dataset).astype(np.float64)
    qq = (q * q).sum(1)
    near = np.full((len(q), config.LID_K[-1]), np.inf)  # squared distances, ascending
    step = utils.CHUNK // 10
    group = 2**27 // step  # queries per product q @ x.T, so that its memory does not grow with the queries
    seen = 0
    for size in sizes:
        base = utils.load_base(args.data, dataset, size)
        while seen < len(base):
            x = base[seen:seen + step].astype(np.float64)
            xx = (x * x).sum(1)
            for s in range(0, len(q), group):
                qx = q[s:s + group] @ x.T

                def update(i):
                    d = qq[i] + xx - 2 * qx[i - s]
                    # without points at distance 0, up to float noise
                    closer = d[(d > 1e-12 * qq[i]) & (d < near[i, -1])]
                    near[i] = np.sort(np.concatenate([near[i], closer]))[:near.shape[1]]

                with ThreadPoolExecutor(args.threads) as pool:
                    list(pool.map(update, range(s, s + len(qx))))
            seen += len(x)

        row = {"dataset": dataset, "size": size, "n_points": len(base)}
        for k in config.LID_K:
            e = lid(np.sqrt(near[:, :k]))
            e = e[np.isfinite(e)]
            row |= {f"lid_k{k}_mean": e.mean(), f"lid_k{k}_median": np.median(e),
                    f"lid_k{k}_p25": np.percentile(e, 25), f"lid_k{k}_p75": np.percentile(e, 75)}
        utils.append_csv(path, [row])
        print(f"lid: {dataset} {size}", flush=True)
