"""Run one fold on Kaggle. Work files stay outside the published notebook output."""

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from hmr_kaggle_data import AUDIT, ROOT, collect, sha_file
from hmr_kaggle_transfer import (
    SEEDS,
    STUDY,
    TOTAL,
    atomic,
    bundle_name,
    check,
    checkpoint_map,
    note,
    package,
    restore,
)


def required_file(name, sha, urls, inputs, folder):
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    if dest.is_file() and sha_file(dest) == sha:
        return dest
    for src in inputs.rglob(name):
        if src.is_file() and sha_file(src) == sha:
            shutil.copyfile(src, dest)
            return dest
    errors = []
    temp = dest.with_suffix(".download")
    for url in urls:
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                with temp.open("wb") as f:
                    for data in r.iter_content(1024**2):
                        f.write(data)
                        check(f.tell() < 180 * 1024**2, "Model file too large")
            check(sha_file(temp) == sha, "Wrong model digest")
            temp.replace(dest)
            return dest
        except (OSError, ValueError, requests.RequestException) as e:
            temp.unlink(missing_ok=True)
            errors.append(type(e).__name__)
    raise RuntimeError(
        f"Aktifkan Internet atau tambahkan {name} asli lewat Add Input. SHA-256 {sha}. {errors}"
    )


def runtime(pipe, fold):
    import torch
    import torchvision
    import ultralytics
    from hmr_abc_gpu import task

    check(sys.version_info >= (3, 11), "Use Kaggle Python 3.11 or newer")
    return {
        "study": STUDY,
        "fold": fold,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "protocol": "ABC T1_HAAR ISO 640 plus ROI v2",
        "schedule": [
            task(pipe, fold, s, kind) for s in SEEDS for kind in ("detector", "roi")
        ],
        "runner_sha256": sha_file(ROOT / "tools/hmr_kaggle_train.py"),
    }


def setup(args, temp):
    import cv2
    import torch
    from hmr_abc_gpu import checked_pipeline, development
    from hmr_abc_prepare import materialize

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pipe = checked_pipeline()
    info = runtime(pipe, args.fold)
    src = temp / "original"
    collect([args.inputs], src)
    for role in ("development", "holdout"):
        spec = materialize(AUDIT, src, src, args.data, args.fold, role)
        print(args.fold, role, spec["photos"], flush=True)
    args.audit = AUDIT
    _, mapping = development(args, pipe, args.fold)
    pipe.trainer_class("T1_HAAR", mapping["val"], mapping["train"])
    return info


def tasks():
    return [(k, s) for s in SEEDS for k in ("detector", "roi")] + [
        ("evaluation", s) for s in SEEDS
    ]


def restore_work(args, info):
    key = args.fold
    current = args.out / bundle_name(key)
    origin = args.resume
    if current.exists():
        check(
            origin is None,
            "Jangan campur hasil lokal dan versi input pada sesi yang sama. Kosongkan RESUME untuk melanjutkan Output lokal.",
        )
        origin = args.out
    if origin is not None:
        meta, _ = restore(origin, key, args.work, layout="gpu", full=True)
        saved = json.loads((args.work / key / "runtime.json").read_text())
        for field in (
            "schedule",
            "torch",
            "torchvision",
            "ultralytics",
            "runner_sha256",
            "fold",
        ):
            check(saved[field] == info[field], "Resume tidak kompatibel pada " + field)
        info["continued_from"] = {
            "status": meta["status"],
            "phase": meta["phase"],
            "gpu": saved.get("gpu"),
        }
    else:
        check(
            not any(args.out.glob(f"AULIYA_{key}_*.zip")),
            "Folder output berisi paket tanpa laporan",
        )
    atomic(args.work / key / "runtime.json", note(info))
    return set(checkpoint_map(args.work, key))


def launch(args):
    import torch
    from hmr_abc_gpu import EXPECTED, WEIGHTS_SHA256, ConvNeXt_Tiny_Weights

    start = time.time()
    deadline = start + 3600 * args.hours
    check(
        0 < args.hours <= 24 and args.interval >= 1 and args.pause_after >= 0,
        "Invalid time or epoch settings",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    args.temp.mkdir(parents=True, exist_ok=True)
    args.data = args.temp / "data"
    args.work = Path(tempfile.mkdtemp(prefix="session-", dir=args.temp)) / "jobs"
    info = setup(args, args.temp)
    print("Fold", args.fold, "| GPU", info["gpu"], "|", info["ultralytics"], flush=True)
    if args.check:
        path = args.out / f"CHECK_{args.fold}.json"
        atomic(
            path,
            note({**info, "mode": "CHECK", "trained": False, "weights_checked": False}),
        )
        print(
            "CHECK selesai. Foto, label, pembagian, dependensi dan konfigurasi sesuai. Belum ada pelatihan."
        )
        return
    check(info["gpu"] is not None, "Pilih Accelerator GPU di Kaggle.")
    done = restore_work(args, info)
    weights = args.temp / "weights" / "yolo26s-seg.pt"
    if any(f"detector_{s}" not in done for s in SEEDS):
        required_file(
            weights.name,
            WEIGHTS_SHA256,
            [
                f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{weights.name}"
            ],
            args.inputs,
            weights.parent,
        )
    if any(f"roi_{s}" not in done for s in SEEDS):
        url = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url
        required_file(
            Path(url).name,
            EXPECTED,
            [url],
            args.inputs,
            Path(torch.hub.get_dir()) / "checkpoints",
        )
    (args.out / f"CHECK_{args.fold}.json").unlink(missing_ok=True)
    gc.collect()
    cache = {}
    package(args.work, args.fold, args.out, "RUNNING", "ready", cache)
    for job, s in tasks():
        name = f"{job}_{s}"
        if name in done:
            print("Sudah selesai", name, flush=True)
            continue
        if time.time() >= deadline or (
            job == "evaluation" and deadline - time.time() < 300
        ):
            package(args.work, args.fold, args.out, "PAUSED", "before_" + name, cache)
            return
        print("Menjalankan", args.fold, name, flush=True)
        script = ROOT / "tools/hmr_kaggle_train.py"
        cmd = [
            sys.executable,
            "-u",
            str(script),
            str(args.work),
            str(args.data),
            str(args.out),
            str(weights),
            args.fold,
            job,
            str(s),
            str(deadline),
            str(args.interval),
            str(args.pause_after),
        ]
        res = subprocess.run(cmd, cwd=ROOT, check=False)
        if res.returncode == 75:
            return
        if res.returncode:
            raise RuntimeError(
                f"{name} dihentikan. Output terakhir yang sudah tersimpan tetap tersedia. Periksa log sebelum melanjutkan."
            )
        done = set(checkpoint_map(args.work, args.fold))
        check(name in done, "Missing completed job")
        package(
            args.work,
            args.fold,
            args.out,
            "COMPLETE" if len(done) == 9 else "RUNNING",
            name,
            cache,
        )
    if len(done) == 9:
        package(args.work, args.fold, args.out, "COMPLETE", "all", cache)
        print((args.work / args.fold / "summary.csv").read_text(), flush=True)
        print(
            "COMPLETE. Unduh semua ZIP dari satu versi. Kirim LAPORAN ke chat dahulu.",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=list(TOTAL))
    p.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--temp", type=Path, default=Path("/kaggle/temp/auliya_abc"))
    p.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    p.add_argument(
        "--resume", type=Path, help="Only your own saved output, one version"
    )
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--pause-after", type=int, default=0)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name in ("inputs", "temp", "out", "resume"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    check(args.inputs.is_dir(), "Invalid Kaggle input folder")
    check(
        not args.temp.is_relative_to(args.out)
        and not args.out.is_relative_to(args.temp),
        "Separate transient data from outputs",
    )
    if args.resume:
        check(
            args.resume.is_dir() and args.resume.is_relative_to(args.inputs),
            "Pilih folder output versi sendiri di Add Input.",
        )
    launch(args)


if __name__ == "__main__":
    main()
