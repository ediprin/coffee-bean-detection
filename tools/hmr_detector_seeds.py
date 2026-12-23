"""Verify the actual T1 seed and prepare repeat fits of the Fold A detector.

A CPU audit does not fit weights. The fit action reuses the original dataset,
initialization and bridge checks. Run each new seed in a separate process.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import ultralytics
from auliya_group_a_oneshot_eval import T1_HAAR_SHA
from hmr_replay import GT, _sha256, audit

from coffee_detector.experiments.run_auliya_official_frequency import WEIGHTS_SHA256

ARM = "T1_HAAR"


def source_hash():
    root = Path(__file__).resolve().parent
    names = [
        "auliya_complementarity_audit",
        "auliya_controlled_cue_intervention",
        "auliya_directional_selectivity_v2",
        "auliya_frequency_angular_response_surface",
        "auliya_frequency_attenuation_training",
    ]
    return hashlib.sha256(
        b"".join(
            (root / (k + ".py")).read_bytes().replace(b"\r\n", b"\n") for k in names
        )
    ).hexdigest()


def check_arguments(pipe, args, seed, arm, policy):
    if seed not in {0, 1, 2} or arm != ARM or policy != "NONE":
        raise ValueError("Incompatible detector or training transform")
    expected = pipe.schedule(seed)
    wrong = [k for k, v in expected.items() if args.get(k) != v]
    if wrong:
        raise ValueError(f"Detector training fields changed: {wrong}")
    if (
        expected["imgsz"] != 640
        or expected["mask_ratio"] != 2
        or expected["multi_scale"] != 0.0
    ):
        raise ValueError("Not the 640 T1 schedule")
    return expected


def verify_checkpoint(path, sha, pipe, seed):
    if _sha256(path) != sha:
        raise ValueError("Checkpoint mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = state["ema"] if state["ema"] is not None else state["model"]
    if type(model).__name__ != "HaarMask2Model":
        raise ValueError("Model architecture changed")
    return check_arguments(
        pipe,
        state["train_args"],
        seed,
        model.surface_training_arm,
        model.surface_policy,
    )


def training_contract(pipe, development, reference):
    if ultralytics.__version__ != "8.4.210" or not __debug__:
        raise RuntimeError("Pinned runtime with assertions required")
    data, train, val = pipe.check_dataset(development)
    gt = json.loads(GT.read_text())
    if set(val.values()) != set(gt):
        raise ValueError("Validation photographs differ")
    sched = verify_checkpoint(reference, T1_HAAR_SHA, pipe, 0)
    if pipe.ARMS[ARM] != ("HAAR", "NONE") or pipe.POLICIES["ISO"] != (0.12, 0, 0.5):
        raise ValueError("Policy changed")
    for seed in (1, 2):
        if pipe.schedule(seed) != {**sched, "seed": seed}:
            raise ValueError("Only seed may vary")
    return (
        data,
        train,
        val,
        gt,
        {
            "protocol": "t1-detector-seeds-fold-a",
            "arm": ARM,
            "checkpoint_seed0": T1_HAAR_SHA,
            "verified_seed0_schedule": sched,
            "planned_detector_seeds": [1, 2],
            "reference_class": "HaarMask2Model",
            "training_policy": "NONE",
            "comparison_inference_policy": "ISO",
            "development_contract": pipe.CONTRACT_SHA,
            "gt_sha256": _sha256(GT),
            "pretrained_required": WEIGHTS_SHA256,
            "bridge_checkpoint_required": pipe.OLD_HAAR_SHA,
            "source_sha": source_hash(),
            "development_photos": {"train": len(train), "validation": len(val)},
            "test_images_read_by_audit": False,
            "trained_by_audit": False,
            "ultralytics": ultralytics.__version__,
            "torch": str(torch.__version__),
            "cuda_visible": torch.cuda.is_available(),
        },
    )


def preflight_seed(pipe, seed):
    if seed not in (1, 2):
        raise ValueError("Seed 0 is the verified baseline")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the existing training pipeline")
    return pipe.schedule(seed)


def fit(pipe, args, contract):
    data, train, val, gt, meta = contract
    seed = args.seed
    sched = preflight_seed(pipe, seed)
    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise ValueError("CUDA device not available")
    device = str(args.device)
    pipe._ensure_runtime(args.pretrained)
    if _sha256(args.bridge) != pipe.OLD_HAAR_SHA:
        raise ValueError("Incorrect historical HAAR_MASK2")
    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    pipe.synthetic(args.pretrained, data, seed, "cuda:" + device)
    pipe.bridge(
        args.bridge,
        data,
        val,
        gt,
        device,
        args.output / "bridge" / f"seed_{seed}",
        meta["source_sha"],
    )
    result = pipe.train_arm(
        ARM,
        seed,
        data,
        train,
        val,
        gt,
        args.pretrained,
        device,
        args.output,
        args.work,
        meta["source_sha"],
    )
    run = result["run_contract"]
    if (
        run["schedule"] != sched
        or run["seed"] != seed
        or run["arm"] != ARM
        or run["policy"] != "NONE"
        or result["test_images_accessed"]
    ):
        raise ValueError("Inconsistent completed run")
    best = args.output / f"seed_{seed}" / ARM / "weights/best.pt"
    if result["checkpoint_sha256"] == T1_HAAR_SHA:
        raise ValueError("Repeated initial detector")
    verify_checkpoint(best, result["checkpoint_sha256"], pipe, seed)
    print("Verified completed detector", seed, result["checkpoint_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("development", type=Path)
    p.add_argument("reference", type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("audit").add_argument("report", type=Path)
    q = sub.add_parser("fit")
    q.add_argument("--seed", type=int, required=True, choices=[1, 2])
    q.add_argument("--device", type=int, default=0)
    for name in ("pretrained", "bridge", "output", "work"):
        q.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    pipe, _ = audit.load_pipeline()
    contract = training_contract(pipe, args.development, args.reference)
    if args.action == "audit":
        with args.report.open("x") as f:
            json.dump(contract[-1], f, indent=2)
            f.write("\n")
        print("Only seed 0 verified. No weights were fitted.")
    else:
        fit(pipe, args, contract)
