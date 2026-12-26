"""Portable evidence bundles. Reading ZIPs here never imports torch or deserializes weights."""

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

STUDY = "auliya-abc-kaggle-v1"
KINDS = {
    "detector": "T1_HAAR",
    "roi": "TWO_STAGE_ROI_V2_MASK_FOCAL",
    "evaluation": "evaluation_grid2",
}
SEEDS = (0, 1, 2)
TOTAL = {"A": 1160, "B": 1060, "C": 1086}
MAX_BYTES = 480 * 1024**2
FIELDS = (
    "macro_f1",
    "mask18",
    "correct",
    "total",
    "wrong",
    "missed",
    "unmatched",
    "macro_local",
    "macro_holes",
    "f1_normal",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def note(obj):
    return (
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def atomic(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".writing")
    tmp.write_bytes(b)
    tmp.replace(p)


def prefix(fold):
    check(fold in TOTAL, "Fold must be A, B or C")
    return f"{STUDY}/fold_{fold}"


def bundle_name(fold, kind="LAPORAN", seed=None):
    prefix(fold)
    suffix = "" if seed is None else f"_s{seed}"
    return f"AULIYA_{fold}_{kind}{suffix}.zip"


def plan(fold):
    """Map exact approved paths between the GPU runner and the Colab directory tree."""
    base = prefix(fold)
    report = bundle_name(fold)
    result = {}
    for seed in SEEDS:
        for kind, arm in KINDS.items():
            remote = f"{base}/seed_{seed}/{arm}"
            local = f"{fold}/{kind}_{seed}"
            if kind == "detector":
                files = {
                    "job.json": "run_contract.json",
                    "complete.json": "complete.json",
                    "run/results.csv": "results.csv",
                    "run/args.yaml": "args.yaml",
                    "run/weights/best.pt": "weights/best.pt",
                    "run/weights/last.pt": "weights/last.pt",
                }
            elif kind == "roi":
                files = {
                    name: name
                    for name in (
                        "job.json",
                        "complete.json",
                        "roi_v2_training_log.csv",
                        "best_roi_v2.pt",
                        "last_roi_v2.pt",
                    )
                }
            else:
                files = {
                    "complete.json": "complete.json",
                    "candidates/index.json": "detector.json",
                    **{
                        "results/" + x: x
                        for x in (
                            "metrics.csv",
                            "means.csv",
                            "predictions.csv.gz",
                            "classes.csv.gz",
                        )
                    },
                }
            for old, new in files.items():
                pack = report
                if new.endswith(".pt"):
                    pack = bundle_name(
                        fold, "MODEL" if "best" in new else "LANJUT", seed
                    )
                result[f"{remote}/{new}"] = (f"{local}/{old}", pack)
    for name in (
        "runtime.json",
        "session.json",
        "summary.csv",
        "per_detector.csv",
        "guide.txt",
    ):
        result[base + "/" + name] = (fold + "/" + name, report)
    return result


def validate_counts(work, fold, seed):
    folder = work / fold / f"evaluation_{seed}"
    rec = json.loads((folder / "complete.json").read_text())
    check(rec["fold"] == fold and rec["detector_seed"] == seed, "Detector origin")
    for kind, s, h in [
        ("detector", seed, rec["detector"]),
        *[("roi", s, rec["roi_by_seed"][str(s)]) for s in SEEDS],
    ]:
        done = json.loads((work / fold / f"{kind}_{s}/complete.json").read_text())
        check(done["sha256"] == h, "Incompatible weights in evaluation")
    rows = list(
        csv.DictReader((folder / "results/metrics.csv").read_text().splitlines())
    )
    expected = {("YOLO", -1)} | {(p, s) for p in ("LABEL", "ROI", "MIX") for s in SEEDS}
    check(
        len(rows) == 10 and {(r["policy"], int(r["seed"])) for r in rows} == expected,
        "Expected ten score rows",
    )
    for r in rows:
        check(
            r["fold"] == fold and int(r["detector_seed"]) == seed,
            "Evaluation fold/seed",
        )
        check(all(math.isfinite(float(r[k])) for k in FIELDS), "Non-finite metric")
        check(
            int(r["total"]) == TOTAL[fold]
            and sum(int(r[k]) for k in ("correct", "wrong", "missed")) == TOTAL[fold],
            "Invalid object accounting",
        )
    return rows


def table(records):
    b = io.StringIO()
    w = csv.DictWriter(b, fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
    return b.getvalue().encode()


def summarize(work, fold):
    stats = []
    for s in SEEDS:
        if not (work / fold / f"evaluation_{s}/complete.json").is_file():
            continue
        rows = validate_counts(work, fold, s)
        for policy in ("YOLO", "LABEL", "ROI", "MIX"):
            sub = [r for r in rows if r["policy"] == policy]
            stats.append(
                {
                    "fold": fold,
                    "detector_seed": s,
                    "policy": policy,
                    "n_rows": len(sub),
                    **{f: sum(float(r[f]) for r in sub) / len(sub) for f in FIELDS},
                }
            )
    if not stats:
        return
    atomic(work / fold / "per_detector.csv", table(stats))
    result = []
    for policy in ("YOLO", "LABEL", "ROI", "MIX"):
        sub = [r for r in stats if r["policy"] == policy]
        result.append(
            {
                "fold": fold,
                "policy": policy,
                "n_detectors": len(sub),
                **{f: sum(r[f] for r in sub) / len(sub) for f in FIELDS},
            }
        )
    atomic(work / fold / "summary.csv", table(result))


def checkpoint_map(work, fold):
    complete = []
    for s in SEEDS:
        for kind in KINDS:
            path = work / fold / f"{kind}_{s}"
            if not (path / "complete.json").is_file():
                continue
            if kind != "evaluation":
                done = json.loads((path / "complete.json").read_text())
                job = json.loads((path / "job.json").read_text())
                check(
                    done["job"] == job
                    and (job["fold"], job["component"], job["seed"]) == (fold, kind, s),
                    "Job mismatch",
                )
                file = "run/weights/best.pt" if kind == "detector" else "best_roi_v2.pt"
                check(digest(path / file) == done["sha256"], "Best changed")
            else:
                validate_counts(work, fold, s)
            complete.append(f"{kind}_{s}")
    return complete


def package(work, fold, out, status, phase, cache=None):
    """Write changed binary ZIPs only, then the small report as the commit marker."""
    check(
        status in {"RUNNING", "PAUSED", "FAILED", "COMPLETE", "CHECKED"},
        "Invalid status",
    )
    out.mkdir(exist_ok=True, parents=True)
    done = checkpoint_map(work, fold)
    check(
        status != "COMPLETE" or len(done) == 9,
        "Incomplete fold cannot be labeled COMPLETE",
    )
    summarize(work, fold)
    atomic(
        work / fold / "session.json",
        note({"status": status, "phase": phase, "done": done, "fold": fold}),
    )
    atomic(
        work / fold / "guide.txt",
        (
            b"Kirim LAPORAN untuk analisis. MODEL menyimpan best dan LANJUT menyimpan last. Simpan semua paket dari versi yang sama.\nUntuk melanjutkan di Kaggle gunakan hanya keluaran Anda sendiri.\n"
        ),
    )
    files = {}
    report = bundle_name(fold)
    for name, (local, pack) in plan(fold).items():
        p = work / local
        if p.is_file():
            check(
                not p.is_symlink() and p.stat().st_size <= MAX_BYTES,
                "Unsafe or oversized member",
            )
            files[name] = {
                "bytes": p.stat().st_size,
                "sha256": digest(p),
                "package": pack,
            }
    meta = {
        "study": STUDY,
        "fold": fold,
        "status": status,
        "phase": phase,
        "done": done,
        "files": files,
    }
    for pack in sorted(
        {v["package"] for v in files.values()}, key=lambda k: k == report
    ):
        names = [k for k, v in files.items() if v["package"] == pack]
        sign = tuple(files[k]["sha256"] for k in names)
        if (
            cache is not None
            and pack != report
            and cache.get(pack) == sign
            and (out / pack).is_file()
        ):
            continue
        tmp = out / ("." + pack + ".writing")
        with ZipFile(tmp, "w") as z:
            for name in names:
                src = work / plan(fold)[name][0]
                z.write(
                    src,
                    name,
                    compress_type=ZIP_STORED if name.endswith(".pt") else ZIP_DEFLATED,
                )
            if pack == report:
                z.writestr(prefix(fold) + "/manifest.json", note(meta))
        check(tmp.stat().st_size < MAX_BYTES, "ZIP too large for this transfer layout")
        tmp.replace(out / pack)
        if cache is not None:
            cache[pack] = sign
    print(f"{fold} {status} {phase} | {len(done)}/9 | {report}", flush=True)
    return meta


def restore(root, fold, dest, *, layout="drive", full=False):
    """Unpack a selected trusted output directory without trusting archive paths."""
    check(layout in ("drive", "gpu"), "Invalid layout")
    base = prefix(fold)
    manifest = base + "/manifest.json"
    report = bundle_name(fold)

    def unique(name):
        found = [f for f in root.rglob(name) if f.is_file()]
        check(len(found) <= 1, "Pilih tepat satu versi output untuk " + name)
        return found[0] if found else None

    source = unique(report)
    expanded = [
        p for p in root.rglob("manifest.json") if p.as_posix().endswith("/" + manifest)
    ]
    check(
        len(expanded) + int(source is not None) == 1,
        "Pilih satu folder Output untuk fold " + fold,
    )
    if source:
        with ZipFile(source) as z:
            check(z.getinfo(manifest).file_size <= 1024**2, "Manifest too big")
            meta = json.loads(z.read(manifest))
    else:
        check(expanded[0].stat().st_size <= 1024**2, "Manifest too big")
        meta = json.loads(expanded[0].read_text())
    check(meta["study"] == STUDY and meta["fold"] == fold, "Different study or fold")
    allowed = plan(fold)
    records = meta["files"]
    check(
        base + "/session.json" in records and base + "/runtime.json" in records,
        "Incomplete metadata",
    )
    for k, v in records.items():
        check(
            k in allowed
            and allowed[k][1] == v["package"]
            and 0 <= v["bytes"] <= MAX_BYTES,
            "Invalid transfer path",
        )
    check(not dest.exists(), "Use a fresh directory to avoid overwriting a run")
    dest.parent.mkdir(parents=True, exist_ok=True)
    missing = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        for pack in sorted({v["package"] for v in records.values()}):
            paths = [k for k, v in records.items() if v["package"] == pack]
            zip_path = unique(pack)
            if not zip_path:
                expanded_paths = {
                    p: [
                        a
                        for a in root.rglob(Path(p).name)
                        if a.as_posix().endswith("/" + p)
                    ]
                    for p in paths
                }
                if (
                    not any(expanded_paths.values())
                    and not full
                    and layout == "drive"
                    and pack != report
                ):
                    missing.append(pack)
                    continue
                check(
                    all(len(items) == 1 for items in expanded_paths.values()),
                    "Paket kurang atau ganda " + pack,
                )
            archive = ZipFile(zip_path) if zip_path else None
            try:
                if archive:
                    approved = set(paths) | ({manifest} if pack == report else set())
                    check(
                        len(archive.namelist()) == len(approved)
                        and set(archive.namelist()) == approved,
                        "Unexpected ZIP members",
                    )
                for member in paths:
                    target = stage / (
                        member if layout == "drive" else allowed[member][0]
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    length = records[member]["bytes"]
                    if archive:
                        check(
                            archive.getinfo(member).file_size == length,
                            "Unexpected size",
                        )
                        reader = archive.open(member)
                    else:
                        f = expanded_paths[member][0]
                        check(f.stat().st_size == length, "Unexpected size")
                        reader = f.open("rb")
                    with reader as stream, target.open("xb") as writer:
                        shutil.copyfileobj(stream, writer, 1024**2)
                    check(
                        digest(target) == records[member]["sha256"],
                        "Digest mismatch " + member,
                    )
            finally:
                if archive:
                    archive.close()
        if layout == "drive":
            atomic(stage / manifest, note(meta))
            atomic(
                stage / base / "receipt.json",
                note({"not_supplied": missing, "verified_status": meta["status"]}),
            )
        else:
            check(
                set(checkpoint_map(stage, fold)) == set(meta["done"]),
                "Completion mismatch",
            )
        stage.rename(dest)
    return meta, missing


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("fold", choices=list(TOTAL))
    p.add_argument("out", type=Path)
    p.add_argument("--require-all", action="store_true")
    args = p.parse_args()
    data, missing = restore(args.input, args.fold, args.out, full=args.require_all)
    print("Status", data["status"], "Belum disertakan", missing)
