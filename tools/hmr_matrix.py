"""GPU study. The historical Fold C continuation and controlled comparison are separate."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import auliya_fold_c_stage1_train as historic
import pandas as pd
import torch
import yaml
from hmr_capture import capture
from hmr_replay import prepare
from hmr_score import ROIFineGrainedClassifier, cached, fuse, infer, save
from hmr_train import GEOMETRY, train
from ultralytics import YOLO

from coffee_detector.analysis.auliya_robusta_preflight import (
    METADATA_SHA256,
    _archive_members,
    _label_name,
    _load_folds,
    _load_manifest,
    _read_text,
    _sha256,
)
from coffee_detector.experiments.prepare_auliya_official_fold_c import (
    prepare_official_fold_c_dev,
    validate_official_fold_c_dev,
)
from coffee_detector.experiments.prepare_auliya_robusta_frequency import ARCHIVE_SHA256
from coffee_detector.experiments.run_auliya_official_frequency import (
    SCHEDULE,
    WEIGHTS_SHA256,
    trainer_for,
)
from coffee_detector.experiments.run_auliya_rgb_mask2 import RgbMask2Trainer

TOOLS = Path(__file__).parent.resolve()
ARMS = {
    "rgb": ("s", 640, "RGB"),
    "rgb1280": ("s", 1280, "RGB"),
    "large": ("l", 640, "RGB"),
    "haar": ("s", 640, "HAAR"),
    "mask2": ("s", 640, "RGB_MASK2"),
    "hm": ("s", 640, "HAAR_MASK2"),
}


def stage(meta, images, fold, dest, test=False):
    if _sha256(meta) != METADATA_SHA256 or _sha256(images) != ARCHIVE_SHA256:
        raise ValueError("Original Zenodo and image archives required")
    with ZipFile(meta) as m, ZipFile(images) as z:
        splits = _load_folds(m, _load_manifest(m))[fold]
        names = yaml.safe_load(_read_text(m, "splits/data_v4_uji" + fold + ".yaml"))[
            "names"
        ]
        if (
            len(names) != 21
            or yaml.safe_load(_read_text(z, "data.yaml"))["names"] != names
        ):
            raise ValueError("Class order mismatch")
        members = _archive_members(z)
        for role in ["test"] if test else ["train", "val"]:
            listing = []
            for item in sorted(splits[role]):
                for source in (item, _label_name(item)):
                    target = dest / "source" / source
                    target.parent.mkdir(parents=True, exist_ok=True)
                    item_info = members[source]
                    if not target.exists() or target.read_bytes() != z.read(item_info):
                        target.write_bytes(z.read(item_info))
                listing.append("./source/" + item)
            (dest / ("val.txt" if test else role + ".txt")).write_text(
                "\n".join(listing) + "\n"
            )
        (dest / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "names": names,
                    "nc": 21,
                    "train": "val.txt" if test else "train.txt",
                    "val": "val.txt",
                },
                sort_keys=False,
            )
        )
    return dest / "data.yaml"


def audit_a(a):
    """Fixed retrospective evaluation. Do not select hyperparameters on this set."""
    from auliya_group_a_oneshot_eval import verify_frozen_checkpoints

    if not a.test:
        raise ValueError(
            "Set --test for the post-hoc audit on previously opened Group A"
        )
    experiments = a.project / "experiments"
    det = (
        experiments
        / "auliya-frequency-attenuation-training-v1/seed_0/T1_HAAR/weights/best.pt"
    )
    frozen = verify_frozen_checkpoints(det, experiments / "auliya-two-stage-roi-v2")
    data = stage(a.meta, a.images, "A", a.work / "audit_a", True)
    out = a.out / "audit_a"
    cache = a.work / "cache_audit_a"
    if not (cache / "index.json").exists():
        capture(data, det, cache, "0", "ISO", 640, True, grid=2)
    info, paths, rows = cached(cache)
    if info["detector"] != _sha256(det) or info["policy"] != "ISO":
        raise ValueError("Incorrect detector or filter")
    out.mkdir(exist_ok=True, parents=True)
    values = [save(out, "top1", rows)]
    for seed, ck in sorted(frozen.items()):
        model = ROIFineGrainedClassifier(pretrained=False)
        model.load_state_dict(
            torch.load(ck, map_location="cpu", weights_only=False)["model"]
        )
        probs, ms = infer(paths, model.cuda().eval(), "orig", "relative", "cuda:0")
        values.append(save(out, f"orig_55_s{seed}", list(fuse(rows, probs, 0.55)), ms))
        del model
    pd.DataFrame(values).to_csv(out / "summary.csv", index=False)
    (out / "inputs.json").write_text(
        json.dumps(
            {
                "role": "posthoc_group_a",
                "detector": info["detector"],
                "classifiers": {k: _sha256(v) for k, v in frozen.items()},
            },
            indent=2,
        )
    )


def continuation(a):
    """Never remove the old lock. Resume only a verified copy, on the original runtime."""
    dev = a.work / "historical_fold_c"
    if not dev.exists():
        prepare_official_fold_c_dev(a.meta, a.images, dev)
    validate_official_fold_c_dev(dev)
    out = a.out / "continuation"
    suffix = Path("seed_0") / historic.FOLD_C_S1_ARM
    src = a.project / "experiments/auliya-fold-c-stage1-v1" / suffix
    dst = out / suffix
    if not dst.exists():
        tmp = dst.with_name(dst.name + ".copy")
        tmp.mkdir(parents=True, exist_ok=False)
        (tmp / "weights").mkdir()
        status = json.loads((src / "progress.json").read_text())
        for key in ["last", "best"]:
            name = f"weights/{key}.pt"
            shutil.copyfile(src / name, tmp / name)
            if _sha256(tmp / name) != status[key + "_sha256"]:
                raise ValueError("Source changed or incomplete. Do not resume.")
        for name in ("run_contract.json", "progress.json", "results.csv"):
            shutil.copyfile(src / name, tmp / name)
        if status != json.loads((tmp / "progress.json").read_text()):
            raise ValueError("Source advanced while copying")
        tmp.rename(dst)
    contract = json.loads((dst / "run_contract.json").read_text())
    if contract["gpu"] != torch.cuda.get_device_name(0) or contract["torch"] != str(
        torch.__version__
    ):
        raise RuntimeError(
            "Resume requires original GPU and Torch. Use matrix for fresh matched runs."
        )
    if not (dst / "validation_result.json").exists():
        historic.train_and_eval(
            dev,
            a.work / "yolo26s-seg.pt",
            out,
            a.work / "resume",
            0,
            80,
            "0",
            True,
            False,
        )
    for seed in a.seeds:
        subprocess.run(
            [
                sys.executable,
                str(TOOLS / "auliya_fold_c_stage2_train_and_eval.py"),
                "--development",
                str(dev),
                "--stage1-dir",
                str(dst),
                "--output",
                str(out / "v3"),
                "--seed",
                str(seed),
                "--device",
                "0",
            ],
            check=True,
        )


def detector(a, fold, seed, key, data):
    size, res, arm = ARMS[key]
    weights = a.work / f"yolo26{size}-seg.pt"
    if size == "s" and _sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("Wrong YOLO26s-seg initialization")
    folder = a.out / fold / f"seed_{seed}" / key
    best = folder / "weights/best.pt"
    last = folder / "weights/last.pt"
    contract = folder / "matrix_contract.json"
    identity = {
        "seed": seed,
        "fold": fold,
        "model": key,
        "init": _sha256(weights),
        "train": _sha256(data.parent / "train.txt"),
        "val": _sha256(data.parent / "val.txt"),
        "config": "hmr-matched-v1",
    }
    if contract.exists() and json.loads(contract.read_text()) != identity:
        raise ValueError("Detector contract changed")
    if (folder / "complete.json").exists():
        if _sha256(best) != json.loads((folder / "complete.json").read_text())["sha"]:
            raise ValueError("Detector changed")
        return best
    trainer = RgbMask2Trainer if arm == "RGB_MASK2" else trainer_for(arm)
    opts = dict(
        SCHEDULE,
        seed=seed,
        imgsz=res,
        batch=4,
        mask_ratio=2 if "MASK2" in arm else 4,
        deterministic=True,
        multi_scale=0.0,
        workers=2,
    )
    folder.mkdir(parents=True, exist_ok=True)
    contract.write_text(json.dumps(identity, indent=2))
    model = YOLO(str(last if last.exists() else weights), task="segment")
    model.train(
        trainer=trainer,
        data=str(data),
        save_dir=str(folder),
        resume=str(last) if last.exists() else False,
        plots=False,
        device="0",
        exist_ok=True,
        **opts,
    )
    (folder / "complete.json").write_text(
        json.dumps({"sha": _sha256(best), "initial": _sha256(weights), "opts": opts})
    )
    return best


def plan(a):
    for fold in a.folds:
        if not a.meta.is_file() and fold == "A" and not a.test:
            pilot = a.work / "pilot.zip"
            if not pilot.exists():
                shutil.copyfile(
                    a.project / "bundles/auliya-robusta-sni-frequency-colab-v1.zip",
                    pilot,
                )
            dev, _ = prepare(a.work)
        else:
            dev = stage(a.meta, a.images, fold, a.work / f"dev_{fold}")
        data = (
            stage(a.meta, a.images, fold, a.work / f"test_{fold}", True)
            if a.test
            else dev
        )
        for seed in a.seeds:
            root = a.out / fold / f"seed_{seed}"
            for name in a.models:
                key = "hm" if name == "hm_iso" else name
                if a.test and (
                    not (root / key / "complete.json").exists()
                    or not (root / "val" / name / "summary.csv").exists()
                ):
                    raise ValueError("Finish development first")
                det = detector(a, fold, seed, key, dev)
                role = "test" if a.test else "val"
                result = root / role / name
                result.mkdir(parents=True, exist_ok=True)
                cache = a.work / "cache" / fold / str(seed) / role / name
                with_roi = name in ("hm_iso", "hm", "rgb")
                if not (cache / "index.json").is_file():
                    if cache.exists():
                        raise RuntimeError(
                            f"Interrupted local cache. Use a fresh work directory: {cache}"
                        )
                    capture(
                        data,
                        det,
                        cache,
                        "0",
                        "ISO" if name == "hm_iso" else "NONE",
                        ARMS[key][1],
                        with_roi,
                    )
                info, paths, rows = cached(cache)
                if info["detector"] != _sha256(det):
                    raise ValueError("Stale cached weights")
                scores = [save(result, "top1", rows)]
                for arm in a.arms if with_roi else []:
                    folder = root / "classifiers" / arm
                    if a.test:
                        ck = folder / "best.pt"
                        prior = json.loads(
                            (root / "val" / name / "inputs.json").read_text()
                        )
                        if (
                            prior["classifiers"].get(arm) != _sha256(ck)
                            or prior["detector"] != info["detector"]
                        ):
                            raise ValueError("Test checkpoint not validated")
                        if not (root / "val" / name / f"{arm}_55.npz").is_file():
                            raise RuntimeError(
                                "Evaluate this exact system on validation first"
                            )
                    else:
                        ck = train(dev, arm, seed, folder)
                    net = ROIFineGrainedClassifier(pretrained=False)
                    net.load_state_dict(
                        torch.load(ck, map_location="cpu", weights_only=False)["model"]
                    )
                    net = net.cuda().eval()
                    prob, ms = infer(
                        paths,
                        net,
                        {"R0_LOW": "low", "R0_RAW": "raw"}.get(arm, "orig"),
                        GEOMETRY[arm],
                        "cuda:0",
                    )
                    for w in (0.55, 1.0):
                        scores.append(
                            save(
                                result,
                                f"{arm}_{int(100 * w)}",
                                list(fuse(rows, prob, w)),
                                ms,
                            )
                        )
                    del net
                pd.DataFrame(scores).to_csv(result / "summary.csv", index=False)
                (result / "inputs.json").write_text(
                    json.dumps(
                        {
                            "fold": fold,
                            "role": role,
                            "detector": info["detector"],
                            "policy": info["policy"],
                            "seed": seed,
                            "model": name,
                            "classifiers": {
                                arm: _sha256(root / "classifiers" / arm / "best.pt")
                                for arm in a.arms
                            }
                            if with_roi
                            else {},
                        },
                        indent=2,
                    )
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("project", "work", "out", "meta", "images"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--mode", choices=["resumeC", "matrix", "auditA"], default="matrix")
    p.add_argument("--seeds", type=int, nargs="+", choices=[0, 1, 2], default=[0, 1, 2])
    p.add_argument("--models", nargs="+", choices=[*ARMS, "hm_iso"], default=["hm_iso"])
    p.add_argument(
        "--arms",
        nargs="+",
        choices=list(GEOMETRY),
        default=["R0", "R0_LOW", "R0_RAW", "R1", "R2", "R3", "R4"],
    )
    p.add_argument("--folds", nargs="+", choices=list("ABC"), default=["A"])
    p.add_argument(
        "--test", action="store_true", help="Locked internal cross-group reporting only"
    )
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Use the GPU runtime for full training")
    if a.mode == "resumeC":
        continuation(a)
    elif a.mode == "auditA":
        audit_a(a)
    else:
        plan(a)
