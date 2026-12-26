"""Verify Auliya images and labels before using them in Kaggle. No split is inferred from directories."""

import argparse
import csv
import gzip
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs/evidence/auliya-abc-2026-12-24/audit"
TABLE_SHA = "08931030113933e09a888ec37bf4ab70c986c82fb18bb71186e71595899ae587"
LIMIT = 16 * 1024**2
NOTICE = """Annotated Robusta Coffee Bean Defect Dataset for Instance Segmentation, Version 2.
Contributors listed in the supplied README (pending confirmation): Yudha Alif Auliya,
Jenq-Shiou Leu, Isti Fadah, Yustri Baihaqi, Adila Chusnul Fatiyah, Muhammad Burhanuddin Fauzi.
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Source and provenance: https://github.com/ediprin/coffee-bean-detection/tree/294c77765b11c1fae76452dfc9a24f3e199efada/docs/evidence/auliya-abc-2026-12-24/source
Original JPEG and annotation bytes. The two unannotated images are omitted.
Repacked by acquisition group for transfer. Use the official v4 role lists for training.
These packages are inputs for a single private Kaggle Dataset. Attach both parts.
"""


def fail_if(bad, reason):
    if bad:
        raise ValueError(reason)


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory():
    file = AUDIT / "images.csv.gz"
    fail_if(sha_file(file) != TABLE_SHA, "Changed source table")
    expected = {}
    with gzip.open(file, "rt", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            photo = r["image"].removeprefix("source/")
            label = photo.replace("/images/", "/labels/")[:-4] + ".txt"
            for name, key in [(photo, "digest"), (label, "label_digest")]:
                fail_if(
                    name in expected
                    or len(PurePosixPath(name).parts) != 3
                    or ".." in PurePosixPath(name).parts,
                    "Invalid source key",
                )
                expected[name] = (r[key], r["group"])
    fail_if(len(expected) != 4292, "Incomplete v4 inventory")
    return expected


def bundle(root_a, root_bc, out):
    expected = inventory()
    out.mkdir(parents=True, exist_ok=True)
    for part, folder in [("A", root_a), ("BC", root_bc)]:
        name = "Auliya_v4_" + part
        target = out / (name + ".zip")
        with ZipFile(target, "x") as z:
            z.writestr(ZipInfo(name + "/CREDIT.txt"), NOTICE)
            for path, (digest, group) in sorted(expected.items()):
                if group not in part:
                    continue
                f = folder / path
                fail_if(sha_file(f) != digest, "Unexpected file " + path)
                z.writestr(ZipInfo(name + "/" + path), f.read_bytes())
        print(target.name, target.stat().st_size, sha_file(target), flush=True)


def collect(inputs, root):
    """Read extracted Kaggle datasets or the ZIPs. Always write a verified allowlist path."""
    expected = inventory()
    pending = {
        key
        for key, (h, _) in expected.items()
        if not (root / key).is_file() or sha_file(root / key) != h
    }

    def use(name, size, read):
        key = "/".join(PurePosixPath(name).parts[-3:])
        if key not in pending or size > LIMIT:
            return
        b = read()
        if hashlib.sha256(b).hexdigest() != expected[key][0]:
            return
        target = root / key
        target.parent.mkdir(exist_ok=True, parents=True)
        temp = target.with_suffix(".tmp")
        temp.write_bytes(b)
        temp.replace(target)
        pending.remove(key)

    archives = []
    for base in inputs:
        if not pending:
            break
        for f in [base] if base.is_file() else base.rglob("*"):
            if not f.is_file():
                continue
            if f.suffix.lower() == ".zip":
                archives.append(f)
            elif f.suffix.lower() in (".jpg", ".txt"):
                use(f.as_posix(), f.stat().st_size, f.read_bytes)
    for path in archives:
        if not pending:
            break
        try:
            with ZipFile(path) as z:
                for inf in z.infolist():
                    use(inf.filename, inf.file_size, lambda inf=inf, z=z: z.read(inf))
        except BadZipFile:
            print("ZIP tidak utuh, diabaikan", path.name)
    if pending:
        counts = {g: sum(expected[k][1] == g for k in pending) for g in "ABC"}
        raise ValueError(
            f"Masukkan kedua paket A dan BC ke Add Input. Berkas kurang atau berbeda menurut grup {counts}. Contoh {min(pending)}"
        )
    print(
        "2.146 foto dan 2.146 label telah cocok dengan SHA-256 inventaris ABC.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("bundle")
    for key in ("root_a", "root_bc", "out"):
        b.add_argument(key, type=Path)
    c = sub.add_parser("collect")
    c.add_argument("root", type=Path)
    c.add_argument("inputs", nargs="+", type=Path)
    args = p.parse_args()
    if args.mode == "bundle":
        bundle(args.root_a, args.root_bc, args.out)
    else:
        collect(args.inputs, args.root)
