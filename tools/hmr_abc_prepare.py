"""Build isolated development and evaluation folders with the official split order."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml
from hmr_abc_audit import SHAPES, _sha256, check_roles, checked_file, paths, required

CONTRACT = "683e996ae5ea070d8f74aa0e7a331907ad17d8124d343b2c081accaada341341"
PARTITIONS = {"development": ("train", "val"), "holdout": ("test",)}


def spec(audit, fold, part):
    required(part in PARTITIONS and fold in SHAPES, "Unknown fold or partition")
    checked_file(audit / "contract.json", CONTRACT)
    contract = json.loads((audit / "contract.json").read_text())
    checked_file(audit / "images.csv.gz", contract["tables"]["images.csv.gz"])
    t = pd.read_csv(audit / "images.csv.gz")
    check_roles(t)
    col = "fold_" + fold
    output = {}
    for r in PARTITIONS[part]:
        rows = t[t[col] == r].sort_values("pos_" + fold)
        required(rows["pos_" + fold].tolist() == list(range(len(rows))), "Split order")
        output[r] = rows
    names = contract["names"]
    data = {"nc": len(names), "names": names}
    if part == "development":
        data.update(train="train.txt", val="val.txt")
    else:
        # Ultralytics requires train and val keys even for model.val(split='test').
        # The training command only accepts the separate development contract.
        data.update(train="test.txt", val="test.txt", test="test.txt")
    return output, data


def listing(frame):
    return "".join(f"./{p}\n" for p in frame.image)


def binding(fold, part, groups, root):
    return {
        "protocol": "auliya-abc-v4-1",
        "audit": CONTRACT,
        "fold": fold,
        "partition": part,
        "photos": {k: len(g) for k, g in groups.items()},
        "lists": {r: _sha256(root / f"{r}.txt") for r in groups},
    }


def verify(audit, root, fold, part):
    root = root.resolve()
    groups, data = spec(audit, fold, part)
    required(
        yaml.safe_load((root / "data.yaml").read_text()) == data,
        "Unexpected dataset configuration",
    )
    required(
        json.loads((root / "partition.json").read_text())
        == binding(fold, part, groups, root),
        "Wrong split contract",
    )
    required(
        {p.name for p in root.glob("*.txt")} == {r + ".txt" for r in groups},
        "Foreign role file",
    )
    expected = set()
    mapping = {}
    for role, g in groups.items():
        required(
            (root / f"{role}.txt").read_text() == listing(g),
            "List diverges from official roles",
        )
        mapping[role] = {}
        for item in g.itertuples():
            jpg, lab = paths(root / "source", item.image)
            for path, digest in ((jpg, item.digest), (lab, item.label_digest)):
                required(
                    path.resolve() == path and path.is_file(),
                    "Unsafe source or missing file",
                )
                checked_file(path, digest)
                expected.add(path)
            mapping[role][str(jpg)] = item.image
    actual = {
        p for p in (root / "source").rglob("*") if p.is_file() and p.suffix != ".cache"
    }
    required(expected == actual, "Unexpected file under source")
    return root / "data.yaml", mapping


def materialize(audit, bc, a, output, fold, part):
    groups, data = spec(audit, fold, part)
    dest = output / fold / part
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / part
            stage.mkdir()
            for role, g in groups.items():
                for row in g.itertuples():
                    root = a if row.group == "A" else bc
                    for src, tgt in zip(
                        paths(root, row.image),
                        paths(stage / "source", row.image),
                        strict=True,
                    ):
                        tgt.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, tgt)
                (stage / f"{role}.txt").write_text(listing(g), newline="\n")
            (stage / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            (stage / "partition.json").write_text(
                json.dumps(binding(fold, part, groups, stage), indent=2) + "\n"
            )
            verify(audit, stage, fold, part)
            stage.rename(dest)
    else:
        verify(audit, dest, fold, part)
    return json.loads((dest / "partition.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "root_bc", "root_a", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--folds", choices=list(SHAPES), nargs="+", default=list(SHAPES))
    p.add_argument(
        "--partitions", choices=list(PARTITIONS), nargs="+", default=["development"]
    )
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    report = []
    for fold in a.folds:
        for part in a.partitions:
            rows = materialize(a.audit, a.root_bc, a.root_a, a.out, fold, part)
            print(fold, part, rows["photos"], flush=True)
            report.append(rows)
    if a.report:
        with a.report.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
