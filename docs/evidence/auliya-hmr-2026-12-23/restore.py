"""Satukan dan verifikasi paket eksperimen Auliya menggunakan Python standar."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ARCHIVES = HERE / "archives"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(name):
    check(name and name not in {".", ".."} and "/" not in name
          and "\\" not in name and ":" not in name, f"Nama berkas tidak sah {name!r}")
    return name


def assemble(meta, target):
    with target.open("xb") as out:
        for part in meta["parts"]:
            path = ARCHIVES / safe_name(part["file"])
            check(path.stat().st_size == part["bytes"], f"Ukuran bagian salah {path.name}")
            check(file_sha256(path) == part["sha256"], f"SHA-256 tidak cocok {path.name}")
            with path.open("rb") as source:
                shutil.copyfileobj(source, out)
    check(target.stat().st_size == meta["bytes"], f"Ukuran arsip salah {target.name}")
    check(file_sha256(target) == meta["sha256"], f"SHA-256 tidak cocok {target.name}")


def verify_members(archive, expected_count):
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        check(len(names) == len(z.infolist()) == expected_count, "Daftar isi tidak cocok")
        for name in names:
            p = PurePosixPath(name)
            check(not p.is_absolute() and ".." not in p.parts and ":" not in name
                  and "\\" not in name, f"Lokasi di dalam arsip tidak aman {name}")
        seen = {"SHA256SUMS.txt"}
        for line in z.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, name = line.split(None, 1)
            name = name.removeprefix("*").removeprefix("./")
            check(name in names and name not in seen, f"Entri tidak sah {name}")
            check(hashlib.sha256(z.read(name)).hexdigest() == digest,
                  f"SHA-256 internal tidak cocok {name}")
            seen.add(name)
        check(seen == names, "Sebagian berkas tidak tercantum pada manifest internal")


def restore(meta, out, verify_only, extract):
    name = safe_name(meta["archive"])
    dest = out / name
    folder = dest.with_suffix("")
    if not verify_only:
        out.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            check(file_sha256(dest) == meta["sha256"], f"Arsip lokal berbeda {dest}")
        if extract and folder.exists():
            raise FileExistsError(f"Pilih folder keluaran baru. Sudah ada {folder}")
    with tempfile.TemporaryDirectory(dir=None if verify_only else out) as tmp:
        assembled = Path(tmp) / name
        assemble(meta, assembled)
        verify_members(assembled, meta["members"])
        if not verify_only:
            if not dest.exists():
                assembled.rename(dest)
            if extract:
                directory = Path(tmp) / "contents"
                with zipfile.ZipFile(dest) as z:
                    z.extractall(directory)
                directory.rename(folder)
    print(f"OK  {name}  {meta['members']} berkas  SHA-256 {meta['sha256']}")


def main():
    manifest = json.loads((ARCHIVES / "manifest.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paket", choices=["all", *manifest], nargs="?", default="all")
    parser.add_argument("--out", type=Path, default=Path("outputs/auliya-hmr"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Periksa tanpa menyimpan ZIP.")
    mode.add_argument("--extract", action="store_true", help="Ekstrak ke subfolder baru.")
    args = parser.parse_args()
    for key, meta in manifest.items():
        if args.paket in {"all", key}:
            restore(meta, args.out, args.verify_only, args.extract)
    if not args.verify_only:
        print(f"Lokasi hasil  {args.out.resolve()}")


if __name__ == "__main__":
    main()
