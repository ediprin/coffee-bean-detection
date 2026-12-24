"""Validate official v4 lists against the original JPEGs, polygons and the earlier inventory.

Read either a source tree with train/valid/test directories or the two previously
verified Fold A and B+C directories. Do not copy any photos into the study.
"""

import argparse
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from coffee_detector.analysis.auliya_robusta_preflight import (
    MANIFEST,
    METADATA_SHA256,
    ROLES,
    _label_name,
    _load_folds,
    _load_manifest,
    _polygon_counts,
    _read_text,
    _sha256,
)

SHAPES = {"A": (676, 119, 1351), "B": (1506, 265, 375), "C": (1468, 258, 420)}
SPLIT_SHA = "bc1136980b3137cfddfc5d0c15fe6136b7245bd445fd61419a2b55b218e8372c"
BLOCK_SHA = "f7a143a04bd446071200afc5a18ec530a9f60840537ecf644932e9ebdb0ada26"


def required(condition, message):
    if not condition:
        raise ValueError(message)


def checked_file(path, expected):
    if _sha256(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def manifest(meta):
    checked_file(meta, METADATA_SHA256)
    with ZipFile(meta) as z:
        src = _load_manifest(z)
        folds = _load_folds(z, src)
        taxonomy = list(
            csv.DictReader(_read_text(z, "taxonomy/label_mapping.csv").splitlines())
        )
        names = [r["name_21"] for r in taxonomy]
        required(
            len(set(names)) == 21
            and [int(r["id_21"]) for r in taxonomy] == list(range(21)),
            "Class order",
        )
        required(
            [i for i, r in enumerate(taxonomy) if r["leakage_free"] == "no"]
            == [18, 19, 20],
            "Taxonomy reuse flags",
        )
        for fold in SHAPES:
            spec = yaml.safe_load(_read_text(z, f"splits/data_v4_uji{fold}.yaml"))
            required(
                spec["names"] == names and spec["nc"] == 21, "YAML taxonomy mismatch"
            )
            for role in ROLES:
                required(
                    spec[role] == f"v4_uji{fold}_{role}.txt", "Unexpected YAML split"
                )
        info = pd.read_csv(z.open(MANIFEST))
        extra = {
            f"{r.split}/images/{Path(r.file).stem}.jpg": r.var
            for r in info.itertuples()
        }
    required(
        len(src) == 2148 and sum(t["group"] == "-" for t in src.values()) == 2,
        "Manifest size",
    )
    return src, folds, extra, names


def check_roles(images, shapes=SHAPES):
    required(images.image.is_unique, "Repeated image id")
    cols = ["fold_" + f for f in shapes]
    required(
        (images[cols].eq("test").sum(axis=1) == 1).all(),
        "Test membership is not unique",
    )
    for fold, expected in shapes.items():
        roles = images["fold_" + fold]
        required(
            tuple(int((roles == k).sum()) for k in ROLES) == expected,
            "Unexpected fold counts",
        )
        required(
            (roles.eq("test") == images.group.eq(fold)).all(), "Test group crossed"
        )
        required(
            not images.groupby("digest")["fold_" + fold].nunique().gt(1).any(),
            "Identical file across partitions",
        )


def paths(root, key):
    p = Path(key)
    required(
        not p.is_absolute()
        and len(p.parts) == 4
        and p.parts[0] == "source"
        and p.parts[1] in ("train", "valid", "test")
        and p.parts[2] == "images"
        and p.suffix == ".jpg"
        and ".." not in p.parts
        and "\\" not in key,
        "Invalid source path",
    )
    name = "/".join(p.parts[1:])
    return root / name, root / _label_name(name)


def validate_one(root, key, rows):
    path, label = paths(root, key)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    required(
        sha == rows.digest.iat[0] and rows.digest.nunique() == 1, f"JPEG checksum {key}"
    )
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        required(
            im.format == "JPEG"
            and (rows.width == w).all()
            and (rows.height == h).all(),
            "Wrong JPEG dimensions",
        )
        im.verify()
    text = label.read_text(encoding="utf-8-sig")
    _polygon_counts(text, key)
    lines = [s.split() for s in text.splitlines() if s.strip()]
    required(len(lines) == len(rows), "Annotation count")
    for (cls, *v), r in zip(lines, rows.itertuples(), strict=True):
        dx, dy = np.ptp(np.array(v, dtype=float).reshape(-1, 2), axis=0)
        length = max(w * dx, h * dy) * 640 / max(w, h)
        required(
            r.class_id == int(cls)
            and abs(length - r.longside640) < 1e-5
            and abs(dx * dy - r.area) < 1e-8,
            f"Annotation differs {key}",
        )
    return _sha256(label)


def visual_blocks(b, objects):
    keys = ["image", "class_id", "gt_index", "group"]
    u = objects[objects.group.isin(["B", "C"])].merge(
        b.rename(columns={"gt": "gt_index"}),
        on=keys,
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    required(
        u._merge.eq("both").all() and u.fold_a_role.eq(u.fold_A).all(),
        "Block alignment",
    )
    rows = []
    for f in SHAPES:
        col = "fold_" + f
        g = u[["image", "block", col]].drop_duplicates()
        required(g.image.is_unique, "Multiple visual blocks per photo")
        for a, c in [("train", "val"), ("train", "test"), ("val", "test")]:
            x = g[g[col] == a]
            y = g[g[col] == c]
            common = set(x.block) & set(y.block)
            rows.append(
                {
                    "fold": f,
                    "first": a,
                    "second": c,
                    "blocks_shared": len(common),
                    "photos_first": len(x),
                    "photos_second": len(y),
                    "photos_first_shared": x.block.isin(common).sum(),
                    "photos_second_shared": y.block.isin(common).sum(),
                }
            )
    return pd.DataFrame(rows)


def run(meta, reference, root_bc, root_a, out):
    src, folds, var, names = manifest(meta)
    checked_file(reference / "split.csv", SPLIT_SHA)
    checked_file(reference / "membership.csv", BLOCK_SHA)
    obj = (
        pd.read_csv(reference / "split.csv")
        .sort_values(["image", "gt_index"])
        .reset_index(drop=True)
    )
    manifest_keys = {"source/" + k for k, r in src.items() if r["group"] != "-"}
    required(
        set(obj.image) == manifest_keys
        and not obj.duplicated(["image", "gt_index"]).any(),
        "Inventory differs",
    )
    for f, roles in folds.items():
        assignment = {
            "source/" + k: (role, i)
            for role, items in roles.items()
            for i, k in enumerate(items)
        }
        obj["fold_" + f] = obj.image.map({k: v[0] for k, v in assignment.items()})
        obj["pos_" + f] = obj.image.map({k: v[1] for k, v in assignment.items()})
    required(obj.split.equals(obj.fold_A), "Fold A mismatch")
    images = (
        obj.drop_duplicates("image")
        .drop(columns=["gt_index", "class_id", "area", "longside640", "split"])
        .copy()
    )
    check_roles(images)
    label_sha = {}
    for key, r in obj.groupby("image", sort=False):
        k = key.removeprefix("source/")
        g = src[k]["group"]
        required(
            r.group.eq(g).all()
            and r.variation.eq(var[k]).all()
            and r.gt_index.tolist() == list(range(src[k]["objects"])),
            "Manifest row differs",
        )
        label_sha[key] = validate_one(root_a if g == "A" else root_bc, key, r)
    images["label_digest"] = images.image.map(label_sha)
    objects = obj.drop(
        columns=["digest", "height", "width", "split", "pos_A", "pos_B", "pos_C"]
    )
    blocks = visual_blocks(pd.read_csv(reference / "membership.csv"), objects)
    summary = []
    supports = []
    for f in SHAPES:
        for role in ROLES:
            t = objects[objects["fold_" + f] == role]
            counts = np.bincount(t.class_id, minlength=21)
            required(len(counts) == 21 and min(counts) > 0, f"Missing class {f} {role}")
            summary.append(
                {
                    "fold": f,
                    "role": role,
                    "groups": "".join(sorted(set(t.group))),
                    "photos": t.image.nunique(),
                    "instances21": len(t),
                    "instances18": sum(counts[:18]),
                    "local": sum(counts[:3]),
                    "holes": sum(counts[:2]),
                    "normal": counts[10],
                    "rare_min": min(counts),
                    "long640_median18": round(
                        t[t.class_id < 18].longside640.median(), 4
                    ),
                }
            )
            for i, name in enumerate(names):
                supports.append(
                    {
                        "fold": f,
                        "role": role,
                        "id": i,
                        "name": name,
                        "n": counts[i],
                        "primary": i < 18,
                    }
                )
    out.mkdir(exist_ok=False, parents=True)
    for t, k in [(images, "images"), (objects, "objects")]:
        t.to_csv(
            out / f"{k}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
        )
    for t, k in [
        (pd.DataFrame(summary), "splits"),
        (pd.DataFrame(supports), "support"),
        (blocks, "bc_blocks"),
    ]:
        t.to_csv(out / f"{k}.csv", index=False)
    (out / "contract.json").write_text(
        json.dumps(
            {
                "protocol": "auliya-v4-abc-1",
                "metadata": METADATA_SHA256,
                "source_inventory": SPLIT_SHA,
                "block_reference": BLOCK_SHA,
                "images_manifest": len(src),
                "unannotated_excluded": 2,
                "n_photos": len(images),
                "unique_jpeg_sha": images.digest.nunique(),
                "objects": len(objects),
                "primary": int((objects.class_id < 18).sum()),
                "names": names,
                "roles": list(ROLES),
                "tables": {p.name: _sha256(p) for p in sorted(out.glob("*csv*"))},
            },
            indent=2,
        )
        + "\n"
    )
    print(pd.DataFrame(summary).to_string(index=False))
    print(blocks.to_string(index=False))
    print("Photos, unique digests", len(images), images.digest.nunique())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("meta", "reference", "root_bc", "root_a", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.meta, a.reference, a.root_bc, a.root_a, a.out)
