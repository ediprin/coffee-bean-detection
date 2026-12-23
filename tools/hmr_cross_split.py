"""Measure exact image overlap and normalized annotation size from verified inputs."""

import hashlib
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from coffee_detector.analysis.auliya_robusta_preflight import (
    MANIFEST,
    METADATA_SHA256,
    _archive_members,
    _label_name,
    _load_folds,
    _load_manifest,
    _sha256,
)
from coffee_detector.experiments.prepare_auliya_robusta_frequency import ARCHIVE_SHA256


def run(metadata, images, dest):
    if _sha256(images) != ARCHIVE_SHA256 or _sha256(metadata) != METADATA_SHA256:
        raise ValueError("Input mismatch")
    with ZipFile(metadata) as z:
        manifest = _load_manifest(z)
        fold = _load_folds(z, manifest)["A"]
        info = pd.read_csv(z.open(MANIFEST))
        variation = dict(
            zip(
                info.split
                + "/images/"
                + info.file.str.replace(".txt", ".jpg", regex=False),
                info["var"],
                strict=True,
            )
        )
    rows = []
    with ZipFile(images) as z:
        pics = _archive_members(z)
        for split, keys in fold.items():
            for k in keys:
                raw = z.read(pics[k])
                with Image.open(BytesIO(raw)) as im:
                    width, height = im.size
                sha = hashlib.sha256(raw).hexdigest()
                labels = (
                    z.read(pics[_label_name(k)])
                    .decode("utf-8-sig")
                    .strip()
                    .splitlines()
                )
                assert len(labels) == manifest[k]["objects"]
                for i, line in enumerate(labels):
                    vals = line.split()
                    xy = np.asarray(vals[1:], float).reshape(-1, 2)
                    w, h = np.ptp(xy, axis=0)
                    assert 0 < w <= 1 and 0 < h <= 1
                    rows.append(
                        {
                            "image": "source/" + k,
                            "digest": sha,
                            "split": split,
                            "group": manifest[k]["group"],
                            "variation": variation[k],
                            "height": height,
                            "width": width,
                            "gt_index": i,
                            "class_id": int(vals[0]),
                            "area": w * h,
                            "longside640": max(w * width, h * height)
                            * 640
                            / max(width, height),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "split.csv", index=False)
    print(
        df.query("class_id<18")
        .groupby(["split", "variation"])
        .agg({"image": "size", "area": "median", "longside640": "median"})
    )
    print(
        "hashes shared across roles",
        int((df.groupby("digest").split.nunique() > 1).sum()),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
