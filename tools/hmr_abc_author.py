"""Summarize archived dataset author results. No model in this command is ours."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from hmr_abc_audit import METADATA_SHA256, checked_file, required

SOURCE = [
    "results/results_21class_beandisjoint.csv",
    "results/results_class_agnostic.csv",
]


def combine(original, agnostic):
    key = ["model", "uji", "seed", "imgsz"]
    a = original[key + ["mask_map5095_18", "mask_map5095_21"]].copy()
    b = agnostic.loc[
        (agnostic.taksonomi_latih == 21) & (agnostic.uji != "acak"),
        key + ["mask_map5095"],
    ]
    paired = a.merge(b, on=key, validate="one_to_one", how="outer", indicator=True)
    expected = {
        (m, g, s, 640)
        for m in ("yolo11s-seg", "yolo26s-seg")
        for g in "ABC"
        for s in range(3)
    }
    required(
        paired._merge.eq("both").all()
        and set(map(tuple, paired[key].values)) == expected,
        "Different model, seed, resolution or fold",
    )
    paired = paired.drop(columns="_merge").rename(
        columns={"mask_map5095": "mask_map5095_agnostic", "uji": "fold"}
    )
    stats = [k for k in paired.columns if k.startswith("mask_")]
    scores = paired[stats].to_numpy()
    required(
        np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all(),
        "Out-of-range score",
    )
    means = paired.groupby(["model", "fold"], as_index=False)[stats].mean()
    return paired.sort_values(["model", "fold", "seed"]), means


def report(meta, out):
    checked_file(meta, METADATA_SHA256)
    with ZipFile(meta) as z:
        raw = [z.read(k) for k in SOURCE]
    stamp = {
        "metadata_sha256": METADATA_SHA256,
        "source_sha256": {
            k: hashlib.sha256(v).hexdigest() for k, v in zip(SOURCE, raw, strict=True)
        },
        "type": "Reaggregation of supplied Version 2 tables. No new detector training.",
    }
    detail, means = combine(*(pd.read_csv(BytesIO(s)) for s in raw))
    out.mkdir(parents=True, exist_ok=False)
    (out / "input.json").write_text(json.dumps(stamp, indent=2) + "\n")
    detail.to_csv(out / "author_runs.csv", index=False)
    means.to_csv(out / "author_means.csv", index=False, float_format="%.10g")
    print(means.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report(a.metadata, a.out)
