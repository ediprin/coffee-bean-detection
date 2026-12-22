"""Find visually similar ROI, without using labels to retrieve or match neighbors."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from hmr_bc_similarity import compare, features, shortlist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def components(n, pairs, threshold):
    keep = pairs[(pairs.texture_corr >= threshold) & (pairs.mae <= 10)]
    a = coo_matrix((np.ones(len(keep)), (keep.i, keep.j)), shape=(n, n))
    return connected_components(a, directed=False)[1]


def main(b, d):
    cv2.setNumThreads(1)
    meta = pd.concat([pd.read_csv(b / f"{g}.csv") for g in "BC"], ignore_index=True)
    raw = np.concatenate([np.load(b / f"{g}.npy", mmap_mode="r")[:, 2] for g in "BC"])
    feat = [features(v) for v in raw]
    s = shortlist(feat)
    s = s @ s.T
    np.fill_diagonal(s, -np.inf)
    group = meta.group.to_numpy()
    neighbors = set()
    for i, values in enumerate(s):
        for same, k in [(True, 12), (False, 4)]:
            possible = np.flatnonzero((group == group[i]) == same)
            for j in possible[np.argsort(-values[possible], kind="stable")[:k]]:
                neighbors.add(tuple(sorted((i, int(j)))))

    def evaluate(pair):
        i, j = pair
        return i, j, *compare(raw[i], raw[j], feat[i][1], feat[j][1])

    print(len(neighbors), flush=True)
    out = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, x in enumerate(pool.map(evaluate, sorted(neighbors))):
            if k % 5000 == 0:
                print(k, flush=True)
            out.append(x)
    pairs = pd.DataFrame(
        out, columns=["i", "j", "texture_corr", "mae", "dx", "dy", "scale"]
    )
    pairs["between"] = group[pairs.i] != group[pairs.j]
    pairs.to_csv(d / "neighbors.csv.gz", index=False)
    for t in (80, 90, 95):
        meta[f"cluster{t}"] = components(len(meta), pairs, t / 100)
        print(
            t,
            meta[f"cluster{t}"].nunique(),
            len(
                pairs[
                    (pairs.texture_corr >= t / 100) & (pairs.mae <= 10) & pairs.between
                ]
            ),
            flush=True,
        )
    meta[
        ["group", "image", "gt", "class_id", "cluster80", "cluster90", "cluster95"]
    ].to_csv(d / "patterns.csv", index_label="id")
    print(
        meta[meta.class_id.isin([0, 1, 11])]
        .groupby(["group", "class_id"])[["cluster80", "cluster90", "cluster95"]]
        .nunique()
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
