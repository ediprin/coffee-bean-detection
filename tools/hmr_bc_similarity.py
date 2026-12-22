"""Label-blind appearance matching for development data, never an identity certificate."""

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def features(x):
    gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = cv2.GaussianBlur(gray, (5, 5), 0.8) - cv2.GaussianBlur(gray, (19, 19), 3)
    return gray, detail


def normalize(x):
    x = x - x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def shortlist(feats):
    def shrink(x):
        return cv2.resize(
            x[40:184, 40:184], (20, 20), interpolation=cv2.INTER_AREA
        ).ravel()

    raw, detail = (normalize(np.array([shrink(t[j]) for t in feats])) for j in (0, 1))
    return np.concatenate((raw, detail), axis=1) / np.sqrt(np.float32(2))


def compare(q, r, qd, rd):
    # Match central texture under small translations and isotropic scale deviations.
    template = qd[56:168, 56:168]
    best = (-1.0, 256.0, 0, 0, 0.0)
    for s in (1.0, 0.97, 1.03):
        if s == 1:
            aligned = rd
        else:
            mat = cv2.getRotationMatrix2D((111.5, 111.5), 0, s)
            aligned = cv2.warpAffine(rd, mat, (224, 224))
        _, score, _, (x, y) = cv2.minMaxLoc(
            cv2.matchTemplate(aligned[44:180, 44:180], template, cv2.TM_CCOEFF_NORMED)
        )
        if score > best[0]:
            im = r if s == 1 else cv2.warpAffine(r, mat, (224, 224))
            mae = np.mean(
                cv2.absdiff(q[56:168, 56:168], im[y + 44 : y + 156, x + 44 : x + 156])
            )
            best = (score, mae, x - 12, y - 12, s)
    return best


def main(b):
    cv2.setNumThreads(1)
    meta = pd.concat([pd.read_csv(b / f"{g}.csv") for g in "BC"], ignore_index=True)
    crops = np.concatenate([np.load(b / f"{g}.npy", mmap_mode="r")[:, 2] for g in "BC"])
    meta["sha"] = [hashlib.sha256(x.tobytes()).hexdigest() for x in crops]
    assert meta.sha.is_unique
    features_all = [features(v) for v in crops]
    coarse = shortlist(features_all)
    outputs = []
    is_train = meta.fold_a_role.eq("train").to_numpy()
    group = meta.group.to_numpy()
    val = meta.index[(~is_train) & meta.class_id.lt(18)]
    for idx, q in enumerate(val):
        scores = coarse @ coarse[q]
        for same in (True, False):
            cand = np.flatnonzero(is_train & ((group == group[q]) == same))
            nearest = cand[np.argsort(-scores[cand], kind="stable")[:6]]
            match = [
                compare(crops[q], crops[j], features_all[q][1], features_all[j][1])
                for j in nearest
            ]
            k = int(np.argmax([v[0] for v in match]))
            j = nearest[k]
            outputs.append(
                [
                    q,
                    j,
                    group[q],
                    group[j],
                    int(meta.class_id[q]),
                    int(meta.class_id[j]),
                    *match[k],
                ]
            )
        if idx % 50 == 0:
            print(idx, flush=True)
    d = b / "results"
    table = pd.DataFrame(
        outputs,
        columns=[
            "query",
            "candidate",
            "q_group",
            "train_group",
            "q_label",
            "train_label",
            "texture_corr",
            "mae",
            "dx",
            "dy",
            "scale",
        ],
    )
    meta[["image", "group", "gt", "class_id", "fold_a_role", "sha"]].to_csv(
        d / "roi_inventory.csv", index=True, index_label="id"
    )
    table.to_csv(d / "similarities.csv", index=False)
    print(table.groupby(["q_group", "train_group"]).texture_corr.describe())
    for corr in [0.80, 0.85, 0.90, 0.95]:
        subset = table[(table.texture_corr >= corr) & (table.mae <= 10)]
        print(
            corr,
            len(subset),
            sum(subset.q_label == subset.train_label),
            subset.groupby(["q_group", "train_group"]).size().to_dict(),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
