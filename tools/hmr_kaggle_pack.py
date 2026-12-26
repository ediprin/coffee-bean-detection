"""Deterministic archive using the Git blobs of the Kaggle source snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/evidence/auliya-kaggle-2026-12-26"
ARCHIVE = DOC / "runner.zip"


def freeze(dest):
    manifest = json.loads((DOC / "source_files.json").read_text())
    with ZipFile(dest, "w") as z:
        for name, sha in sorted(manifest["blobs"].items()):
            source = ROOT / name
            if not source.resolve().is_relative_to(ROOT):
                raise ValueError(name)
            b = source.read_bytes()
            h = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
            if h != sha:
                raise ValueError("Changed Git source " + name)
            z.writestr(ZipInfo(name), b, compress_type=ZIP_STORED)
        z.writestr(
            ZipInfo("source_files.json"), (DOC / "source_files.json").read_bytes()
        )
    print(dest.name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ARCHIVE)
    freeze(p.parse_args().out)
