"""Save and restore lossless 1280 validation batches, with no raw image data."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

DETECTOR = "a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2"
KEYS = {"key", "gt", "gt_boxes", "boxes", "input_hw", "box", "mask", "cls", "conf"}
N = 1351


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def ordered(path):
    rows = {}
    with path.open() as f:
        for x in csv.DictReader(f):
            rows.setdefault(x["image"], []).append(int(x["class_id"]))
    if len(rows) != N or sum(map(len, rows.values())) != 1352:
        raise ValueError("Unexpected Group A membership")
    return list(rows.items())


def validate(raw, item):
    key, labels = item
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if (
            set(z.files) != KEYS
            or str(z["key"]) != key
            or sorted(z["gt"].tolist()) != sorted(labels)
        ):
            raise ValueError("Image, fields or annotations do not match")
        for k in KEYS - {"key"}:
            if not np.isfinite(z[k]).all():
                raise ValueError(k)
        count = len(z["conf"])
        if not (
            0 <= count <= 300
            and (z["conf"] >= 0.001 - 1e-7).all()
            and (z["conf"] <= 1).all()
        ):
            raise ValueError("Invalid scores")
        if z["cls"].shape != (count,) or (z["cls"] < 0).any() or (z["cls"] > 20).any():
            raise ValueError("Invalid predicted classes")
        if z["boxes"].shape != (count, 4) or z["gt_boxes"].shape != (len(labels), 4):
            raise ValueError("Invalid box arrays")
        if max(z["input_hw"]) not in (1280, 1312):
            raise ValueError("Incorrect resolution")
        for k in ["box", "mask"]:
            if (
                z[k].shape != (len(labels), count)
                or np.any(z[k] < 0)
                or np.any(z[k] > 1.00001)
            ):
                raise ValueError("Bad overlap data")


def pack(cache, order, dest, start, end):
    if not (0 <= start < end <= N and start % 4 == 0 and (end == N or end % 4 == 0)):
        raise ValueError("Part must contain whole batches")
    entries = ordered(order)
    dest.mkdir(parents=True, exist_ok=True)
    name = dest / f"group_a_{start:05}_{end:05}.zip"
    if name.exists():
        raise FileExistsError(name)
    tmp = name.with_suffix(".partial")
    checks = {}
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for i in range(start, end):
            k = f"{i:05}.npz"
            raw = (cache / k).read_bytes()
            validate(raw, entries[i])
            checks[k] = digest(raw)
            z.writestr(k, raw)
        z.writestr(
            "manifest.json",
            json.dumps(
                {
                    "start": start,
                    "end": end,
                    "detector": DETECTOR,
                    "order": digest(order.read_bytes()),
                    "sha256": checks,
                },
                indent=2,
            ),
        )
    tmp.replace(name)
    print(name, digest(name.read_bytes()), flush=True)


def restore(parts, order, out=None):
    entries = ordered(order)
    cursor = 0
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    for part in sorted(parts.glob("group_a_*.zip")):
        with ZipFile(part) as z:
            spec = json.loads(z.read("manifest.json"))
            end = spec["end"]
            if not (
                spec["start"] == cursor
                and cursor < end <= N
                and (end == N or end % 4 == 0)
                and spec["order"] == digest(order.read_bytes())
                and spec["detector"] == DETECTOR
            ):
                raise ValueError("Inconsistent part metadata")
            expected = [f"{i:05}.npz" for i in range(cursor, end)]
            if (
                z.namelist() != expected + ["manifest.json"]
                or sorted(spec["sha256"]) != expected
            ):
                raise ValueError("Unexpected member list")
            for k in expected:
                raw = z.read(k)
                if digest(raw) != spec["sha256"][k]:
                    raise ValueError(k)
                validate(raw, entries[cursor])
                if out is not None:
                    (out / k).write_bytes(raw)
                cursor += 1
    if not cursor:
        raise ValueError("No checkpoints")
    print("Verified", cursor, "Group A images")
    return cursor


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("order", type=Path)
    p.add_argument("parts", type=Path)
    a = p.add_subparsers(required=True, dest="cmd")
    q = a.add_parser("pack")
    q.add_argument("cache", type=Path)
    q.add_argument("start", type=int)
    q.add_argument("end", type=int)
    q = a.add_parser("restore")
    q.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.cmd == "pack":
        pack(args.cache, args.order, args.parts, args.start, args.end)
    else:
        restore(args.parts, args.order, args.out)
