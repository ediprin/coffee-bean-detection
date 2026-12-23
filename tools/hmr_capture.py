"""Cache predictions once per detector. No GT is used to choose or crop a proposal."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from hmr_replay import GT, _sha256, audit, v2
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou, mask_iou

from coffee_detector.auliya_roi_classifier import (
    match_stage1_21_probs,
    predicted_roi_batch,
)
from coffee_detector.experiments.compare_auliya_mask2 import _metrics


def capture(
    data,
    weights,
    out,
    device,
    policy,
    size,
    with_roi,
    fingerprints=None,
    grid=None,
    *,
    agnostic=True,
    batch_size=4,
    nms=None,
    test_paths=None,
    record_gt_boxes=False,
    resume=None,
):
    if ultralytics.__version__ != "8.4.210":
        raise ValueError("Use ultralytics==8.4.210")
    out.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(weights), task="segment")
    head = model.model.model[-1]
    pipeline, _ = audit.load_pipeline()
    paths = pipeline.paths_for(data, "val") if test_paths is None else test_paths
    if fingerprints is not None and set(paths.values()) != set(fingerprints):
        raise ValueError("Unexpected validation membership")
    seen = []

    class Capture(pipeline.validator_for(policy, allowed=paths)):
        def get_dataloader(self, dataset_path, batch_size):
            loader = super().get_dataloader(dataset_path, batch_size)
            if resume is None:
                return loader
            if not (
                size == 1280
                and grid == 2
                and policy == "ISO"
                and record_gt_boxes
                and not with_roi
                and batch_size == 4
                and agnostic
                and nms is None
            ):
                raise ValueError("Resumption limited to the 1280 control")
            from hmr_res1280_resume import ContinueLoader

            return ContinueLoader(loader, self, paths, resume[0], out, seen, resume[1])

        def preprocess(self, batch):
            self.rgb = (
                batch["img"]
                .detach()
                .cpu()
                .permute(0, 2, 3, 1)
                .contiguous()
                .numpy()
                .copy()
            )
            return super().preprocess(batch)

        def postprocess(self, preds):
            results = super().postprocess(preds)
            if with_roi:
                det, raw = preds[0][0], preds[1]
                s = raw.get("one2one", raw)["scores"].sigmoid().transpose(1, 2).float()
                dense = (
                    det.ndim == 3 and det.shape[1] >= 25 and det.shape[2] == s.shape[1]
                )
                idx = None if dense else head.get_topk_index(s, head.max_det)[2]
                self.probs = [
                    match_stage1_21_probs(
                        det[i],
                        s[i],
                        p,
                        float(self.args.conf),
                        self.args.max_det,
                        None if dense else idx[i],
                    )
                    for i, p in enumerate(results)
                ]
            return results

        def update_metrics(self, preds, batch):
            for i, p in enumerate(preds):
                path = Path(batch["im_file"][i]).resolve()
                key = paths[str(path)]
                g = self._prepare_batch(i, batch)
                gt = g["cls"].cpu().numpy().astype(int).reshape(-1)
                if fingerprints is not None and size == 640:
                    sig = hashlib.sha256(
                        gt.tobytes()
                        + g["bboxes"].cpu().numpy().tobytes()
                        + g["masks"].cpu().numpy().astype(bool).tobytes()
                    ).hexdigest()
                    if sig != fingerprints[key]:
                        raise ValueError(f"Wrong annotation fingerprint {key}")
                box = box_iou(g["bboxes"], p["bboxes"])
                mask = (
                    mask_iou(g["masks"].flatten(1), p["masks"].flatten(1))
                    if len(p["cls"])
                    else box
                )
                d = {
                    "key": key,
                    "gt": gt,
                    "box": box.cpu().numpy(),
                    "mask": mask.cpu().numpy(),
                    "conf": p["conf"].cpu().numpy(),
                    "cls": p["cls"].cpu().numpy().astype(int),
                    "boxes": p["bboxes"].cpu().numpy(),
                    "input_hw": self.input_hw,
                }
                if record_gt_boxes:
                    d["gt_boxes"] = g["bboxes"].cpu().numpy()
                if with_roi:
                    ids = torch.where(p["conf"] >= 0.05)[0]
                    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                    opts = {
                        "boxes": p["bboxes"][ids],
                        "masks": p["masks"][ids],
                        "input_hw": self.input_hw,
                        "ratio_pad": batch["ratio_pad"][i],
                        "bg_alpha": 0.35,
                    }
                    d["orig"], d["relative"] = predicted_roi_batch(
                        rgb, **opts, intrinsic=False
                    )
                    if test_paths is None:
                        _, d["shape"] = predicted_roi_batch(rgb, **opts, intrinsic=True)
                        # The low-detail control uses the exact pre-filter RGB tensor, stripped of padding
                        # and projected back to source coordinates to hold the box, mask, padding and
                        # interpolation in the final ROI extraction fixed.
                        (gy, gx), (px, py) = opts["ratio_pad"]
                        h, w = rgb.shape[:2]
                        low = self.rgb[i][
                            int(py) : int(py) + round(h * gy),
                            int(px) : int(px) + round(w * gx),
                        ]
                        d["low"], _ = predicted_roi_batch(
                            cv2.resize(low, (w, h)), **opts, intrinsic=False
                        )
                        d["raw"], _ = predicted_roi_batch(
                            rgb, **dict(opts, bg_alpha=1.0), intrinsic=False
                        )
                    d["s1"] = self.probs[i][ids].cpu().numpy()
                np.savez(out / f"{len(seen):05}.npz", **d)
                seen.append(key)
            return super().update_metrics(preds, batch)

    metrics = model.val(
        validator=Capture,
        data=str(data),
        split="val" if test_paths is None else "test",
        imgsz=size,
        mask_ratio=(grid or (4 if size == 1280 else 2)),
        batch=batch_size,
        workers=0,
        device=device,
        half=False,
        conf=0.001,
        iou=0.7,
        max_det=300,
        agnostic_nms=agnostic,
        plots=False,
        save_txt=False,
        save_json=False,
        project=str(out),
        name="log",
        **({"nms": nms} if nms is not None else {}),
    )
    if len(seen) != len(paths) or set(seen) != set(paths.values()):
        raise ValueError("Incomplete evaluation")
    report = {
        "count": len(seen),
        **({"split": "test"} if test_paths is not None else {}),
        "agnostic_nms": agnostic,
        "batch": batch_size,
        "nms": nms,
        "mask_ratio": grid or (4 if size == 1280 else 2),
        "size": size,
        "policy": policy,
        "detector": _sha256(weights),
        "with_roi": with_roi,
        "device": device,
        "params": sum(p.numel() for p in model.model.parameters()),
        "names": model.names,
        "metrics": _metrics(metrics),
    }
    if resume is not None:
        report["resumed_images"] = resume[1]
        report["metrics"].pop("runtime_ms_per_image", None)
    (out / "index.json").write_text(json.dumps(report, indent=2))
    print(out.name, report["metrics"]["mask_map50_95_18"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "runs", nargs="+", choices=["hm_iso", "rgb", "haar", "mask2", "hm", "rgb1280"]
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    for key in a.runs:
        stem = {"rgb": "r", "rgb1280": "r", "haar": "h", "mask2": "m"}.get(key, "best")
        f = a.folder.resolve()
        ck = f / (stem + ".pt")
        expected = (
            v2.T1_HAAR_SHA
            if stem == "best"
            else json.loads((f / f"verify{stem}.json").read_text())["checkpoint_sha256"]
        )
        if _sha256(ck) != expected:
            raise ValueError("Weights differ from training report")
        capture(
            f / "dev/data.yaml",
            ck,
            f / "cache" / key,
            a.device,
            "ISO" if key == "hm_iso" else "NONE",
            1280 if key == "rgb1280" else 640,
            key in ["hm_iso", "rgb", "hm"],
            json.loads(GT.read_text()),
            grid=2,
        )
