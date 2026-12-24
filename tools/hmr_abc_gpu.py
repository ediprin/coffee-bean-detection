"""Train and score fold-bound YOLO and ROI v2 models, or verify development data on CPU.

The preflight never trains or accesses test photographs. Use separate fresh module
processes for each job. Pass only work directories created by this script.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import ultralytics
from hmr_abc_audit import SHAPES, _sha256, checked_file, required
from hmr_abc_detector_eval import measure, write_tables
from hmr_abc_features import EXPECTED
from hmr_abc_fit import SEEDS
from hmr_abc_prepare import CONTRACT, verify
from hmr_capture import capture
from hmr_detector_seeds import ARM, check_arguments, source_hash, verify_checkpoint
from hmr_replay import REPO, audit, v2
from hmr_score import cached, infer
from torchvision.models import ConvNeXt_Tiny_Weights
from ultralytics import YOLO

from coffee_detector.auliya_roi_classifier import ROIFineGrainedClassifier
from coffee_detector.experiments.run_auliya_official_frequency import WEIGHTS_SHA256

REFERENCE = REPO / "docs/evidence/auliya-1280-2026-12-24/seed_audit.json"
REFERENCE_SHA = "0ff624163e7169389ce6f6fc4b95e88491243c4907b81fecfccd6e3f67371640"
ROI = {"epochs": 25, "batch_size": 32, "bg_alpha": 0.35}
FILES = {"roi": "best_roi_v2.pt", "detector": "run/weights/best.pt"}


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2)
        stream.write("\n")


def checked_pipeline():
    checked_file(REFERENCE, REFERENCE_SHA)
    baseline = json.loads(REFERENCE.read_text())
    required(
        __debug__ and ultralytics.__version__ == baseline["ultralytics"],
        "Use ultralytics 8.4.210 and assertions",
    )
    required(
        source_hash() == baseline["source_sha"]
        and WEIGHTS_SHA256 == baseline["pretrained_required"],
        "Changed training source",
    )
    pipeline, _ = audit.load_pipeline()
    required(
        pipeline.ARMS[ARM] == ("HAAR", "NONE")
        and pipeline.POLICIES["ISO"] == (0.12, 0, 0.5),
        "Unexpected policy",
    )
    for seed in SEEDS:
        check_arguments(
            pipeline,
            {**baseline["verified_seed0_schedule"], "seed": seed},
            seed,
            ARM,
            "NONE",
        )
    return pipeline


def task(pipe, fold, seed, kind):
    required(fold in SHAPES and seed in SEEDS and kind in FILES, "Invalid task")
    return {
        "fold": fold,
        "seed": seed,
        "component": kind,
        "contract": CONTRACT,
        "reference": REFERENCE_SHA,
        "training": pipe.schedule(seed) if kind == "detector" else ROI,
        "pretrained": WEIGHTS_SHA256 if kind == "detector" else EXPECTED,
        "arm": ARM if kind == "detector" else "ROI_V2",
        "roi_code": _sha256(Path(v2.__file__)),
        "roi_model": _sha256(REPO / "src/coffee_detector/auliya_roi_classifier.py"),
    }


def development(args, pipe, fold):
    data, paths = verify(
        args.audit, args.data / fold / "development", fold, "development"
    )
    for role in ("train", "val"):
        required(pipe.paths_for(data, role) == paths[role], "Dataset list changed")
    required(
        set(paths) == {"train", "val"} and set(paths["train"]).isdisjoint(paths["val"]),
        "Role mismatch",
    )
    return data, paths


def preflight(args, pipe):
    log = {
        "trained": False,
        "test_photos_read": False,
        "cuda_visible": torch.cuda.is_available(),
        "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__,
        "holdout_policy": "ISO",
        "folds": [],
    }
    for fold in SHAPES:
        data, paths = development(args, pipe, fold)
        pipe.trainer_class(ARM, paths["val"], paths["train"])
        log["folds"].append(
            {
                "fold": fold,
                "development": _sha256(data.parent / "partition.json"),
                "photos": {k: len(v) for k, v in paths.items()},
                "jobs": [task(pipe, fold, s, c) for s in SEEDS for c in FILES],
            }
        )
    args.work.mkdir(exist_ok=True, parents=True)
    write(args.work / "preflight.json", log)


def folder(args, kind, seed):
    return args.work / args.fold / f"{kind}_{seed}"


def gpu(index):
    if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
        raise RuntimeError("No matching CUDA device for the training or scoring job")
    torch.cuda.set_device(index)
    return str(index)


def roi_model(path, seed):
    state = torch.load(path, weights_only=True, map_location="cpu")
    required(
        state["seed"] == seed
        and state["bg_alpha"] == ROI["bg_alpha"]
        and 0 <= state["epoch"] < ROI["epochs"],
        "Wrong classifier",
    )
    model = ROIFineGrainedClassifier(pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def train(args, pipe):
    device = gpu(args.device)
    fold, seed, kind = args.fold, args.seed, args.action
    contract = task(pipe, fold, seed, kind)
    data, paths = development(args, pipe, fold)
    out = folder(args, kind, seed)
    if kind == "detector":
        pipe._ensure_runtime(args.pretrained)
    else:
        url = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url
        torch.hub.load_state_dict_from_url(url, check_hash=True, weights_only=True)
        checked_file(
            Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name, EXPECTED
        )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "job.json", contract)
    expected = out / FILES[kind]
    if kind == "detector":
        torch.manual_seed(seed)
        yolo = YOLO(str(args.pretrained.resolve()), task="segment")
        yolo.train(
            trainer=pipe.trainer_class(ARM, paths["val"], paths["train"]),
            data=str(data),
            save_dir=str(out / "run"),
            device=device,
            resume=False,
            plots=False,
            **pipe.schedule(seed),
        )
        required(
            Path(yolo.trainer.best).resolve() == expected.resolve(),
            "Unexpected output folder",
        )
        verify_checkpoint(expected, _sha256(expected), pipe, seed)
    else:
        names = json.loads((args.audit / "contract.json").read_text())["names"]
        best, ran = v2.train_masked_roi_v2(
            [Path(p) for p in paths["train"]],
            [Path(p) for p in paths["val"]],
            names,
            out,
            seed,
            device=device,
            **ROI,
        )
        required(ran and best == expected, "Fresh ROI fit required")
        roi_model(expected, seed)
    development(args, pipe, fold)
    write(
        out / "complete.json",
        {
            "job": contract,
            "sha256": _sha256(expected),
            "test_photos_read": False,
            "torch": str(torch.__version__),
            "ultralytics": ultralytics.__version__,
        },
    )


def checkpoint(args, pipe, kind, seed):
    d = folder(args, kind, seed)
    expected = task(pipe, args.fold, seed, kind)
    job = json.loads((d / "job.json").read_text())
    done = json.loads((d / "complete.json").read_text())
    required(
        job == done["job"] == expected and done["test_photos_read"] is False,
        "Model origin mismatch",
    )
    src = d / FILES[kind]
    checked_file(src, done["sha256"])
    return src


def score(args, pipe):
    device = gpu(args.device)
    detector = checkpoint(args, pipe, "detector", args.seed)
    verify_checkpoint(detector, _sha256(detector), pipe, args.seed)
    rois = [checkpoint(args, pipe, "roi", s) for s in SEEDS]
    required(len(set(map(_sha256, rois))) == len(SEEDS), "Repeated classifier")
    data, paths = verify(
        args.audit, args.data / args.fold / "holdout", args.fold, "holdout"
    )
    out = folder(args, "evaluation", args.seed)
    out.mkdir(parents=True, exist_ok=False)
    capture(
        data,
        detector,
        out / "candidates",
        device,
        "ISO",
        640,
        True,
        grid=2,
        agnostic=True,
        batch_size=4,
        test_paths=paths["test"],
    )
    idx, files, rows = cached(out / "candidates")
    required(
        idx["detector"] == _sha256(detector)
        and len(rows) == SHAPES[args.fold][2]
        and {str(r["key"]) for r in rows} == set(paths["test"].values()),
        "Invalid capture",
    )
    predictions = {}
    for s, roi in enumerate(rois):
        dev = "cuda:" + device
        probs, _ = infer(files, roi_model(roi, s).to(dev), "orig", "relative", dev)
        predictions["ROI_V2", s] = np.concatenate(probs)
    frames = measure(rows, predictions.items(), args.fold, args.seed)
    write_tables(frames, out / "results")
    write(
        out / "complete.json",
        {
            "fold": args.fold,
            "detector_seed": args.seed,
            "detector": _sha256(detector),
            "roi_by_seed": {s: _sha256(r) for s, r in enumerate(rois)},
            "holdout": _sha256(data.parent / "partition.json"),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "data", "work"):
        p.add_argument(name, type=Path)
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("preflight")
    for action in ("detector", "roi", "score"):
        sub = subs.add_parser(action)
        sub.add_argument("--fold", choices=list(SHAPES), required=True)
        sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
        sub.add_argument("--device", type=int, default=0)
        if action == "detector":
            sub.add_argument("--pretrained", required=True, type=Path)
    args = p.parse_args()
    args.work = args.work.resolve()
    torch.set_num_threads(1)
    pipe = checked_pipeline()
    if args.action == "preflight":
        preflight(args, pipe)
    elif args.action == "score":
        score(args, pipe)
    else:
        train(args, pipe)


if __name__ == "__main__":
    main()
