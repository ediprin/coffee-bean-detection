"""Select matched examples using a stable ordering, with the same proposal across three ROI seeds."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_complementarity_audit import match


def main(base):
    res = base / "results"
    o = pd.read_csv(res / "objects.csv.gz")
    a = pd.read_csv(res / "roi_predictions.csv")
    for key in ["image", "class_id", "order", "gt"]:
        assert (o[key] == a[key]).all()
    y = o.class_id
    t = a[[f"roi_masked_lin55_{s}" for s in range(3)]].to_numpy()
    agree = (np.ptp(t, axis=1) == 0) & (t[:, 0] < 21)
    o["trained"] = t[:, 0]
    o["native"] = o.haar_mask2__native__none__none__native
    o["ridge"] = o.haar_mask2__full__raw__SCL__lin55
    batch = {}
    for path in sorted((base / "cache/haar_mask2").glob("*.npz")):
        with np.load(path) as z:
            batch[str(z["key"])] = path
    chosen = []
    raw = []
    masked = []
    types = [
        (
            "Pulih dari kesalahan YOLO",
            (o.native != y) & (o.trained == y) & (o.ridge != y),
        ),
        (
            "Dipulihkan kedua sistem",
            (o.native != y) & (o.trained == y) & (o.ridge == y),
        ),
        ("Kesalahan baru ROI v2", (o.native == y) & (o.trained != y)),
        ("Kesalahan yang bertahan", (o.native != y) & (o.trained != y)),
    ]
    for title, cond in types:
        eligible = o[
            cond
            & agree
            & (o.native < 21)
            & (o.ridge < 21)
            & (y < 18)
            & ~o.image.isin([x["image"] for x in chosen])
        ]
        for j, v in eligible.sort_values(["class_id", "image", "gt"]).iterrows():
            with np.load(batch[v.image]) as z:
                det = match(z["box"], z["conf"], 0.25, 0.50)[v["order"]]
                ix = np.flatnonzero(np.flatnonzero(z["conf"] >= 0.05) == det)[0]
                correct = True
                for s in range(3):
                    with np.load(base / "inputs" / f"roi_orig_s{s}.npz") as pred:
                        first = int(pred["lengths"][: int(batch[v.image].stem)].sum())
                        p = pred["probs"][first : first + len(z["s1"])]
                    conf = z["conf"].copy()
                    conf[conf >= 0.05] = (0.45 * z["s1"] + 0.55 * p).max(1)
                    if match(z["box"], conf, 0.25, 0.50).get(v["order"]) != det:
                        correct = False
                if not correct:
                    continue
                chosen.append(
                    {
                        "label": title,
                        "row": j,
                        "image": v.image,
                        "gt": v["gt"],
                        "class_id": v.class_id,
                        "native": v.native,
                        "ridge": v.ridge,
                        "trained": v.trained,
                        "shared": v.shared,
                        "proposal": int(det),
                    }
                )
                raw.append(z["raw"][ix])
                masked.append(z["orig"][ix])
                break
    pd.DataFrame(chosen).to_csv(res / "illustrations.csv", index=False)
    np.savez_compressed(base / "pictures.npz", raw=raw, masked=masked)
    print(pd.DataFrame(chosen).drop(columns=["image"]).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
