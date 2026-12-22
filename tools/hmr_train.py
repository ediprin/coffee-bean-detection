"""Controlled ROI ablations. Keep V2 losses, selection and 0.55 fusion fixed throughout."""

import random

import cv2
import numpy as np
import torch
from auliya_roi_v2_train_and_eval import _hard_class_weights, _label_for_image
from torch.utils.data import DataLoader, Dataset

from coffee_detector.auliya_roi_classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ClassBalancedFocalLoss,
    ROIFineGrainedClassifier,
    compute_geom_features,
    compute_intrinsic_mask_geom_features,
    crop_mask_guided_roi_rgb,
    extract_gt_instances_from_label,
)

GEOMETRY = {
    "R0": "relative",
    "R1": "none",
    "R2": "shape",
    "R3": "shape",
    "R4": "shape",
    "R5": "shape",
    "R0_LOW": "relative",
    "R0_RAW": "relative",
}


def perturbed_view(image, box, poly, seed):
    """Jitter the inferred boundary and box. Never truncate the annotated object."""
    h, w = image.shape[:2]
    x, y, r, b = box
    rng = np.random.default_rng(seed)
    dx, dy = (r - x) * 0.06, (b - y) * 0.06
    left, top, right, bottom = rng.uniform(0, 1, 4)
    xy = (
        max(0, x - left * dx),
        max(0, y - top * dy),
        min(w, r + right * dx),
        min(h, b + bottom * dy),
    )
    if poly is not None:
        off = np.floor([x, y]).astype(int) - 12
        mask = np.zeros((int(b - y) + 26, int(r - x) + 26), np.uint8)
        cv2.fillPoly(mask, [np.round(poly - off).astype(np.int32)], 1)
        size = 2 * int(np.clip(round(0.01 * max(b - y, r - x)), 1, 9)) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        op = cv2.dilate if rng.random() < 0.5 else cv2.erode
        contours, _ = cv2.findContours(
            op(mask, kernel), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if (
            contours
            and cv2.contourArea(max(contours, key=cv2.contourArea)) > 0.8 * mask.sum()
        ):
            poly = (max(contours, key=cv2.contourArea).reshape(-1, 2) + off).astype(
                np.float32
            )
    return (
        crop_mask_guided_roi_rgb(image, xy, polygon_xy=poly, bg_alpha=0.35),
        compute_intrinsic_mask_geom_features(xy, polygon_xy=poly),
    )


def examples(paths, low=False, perturb=False, raw=False):
    """Read one source image at a time. LOW is a resize round-trip before cropping."""
    for num, path in enumerate(paths):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        if low:
            s = 640 / max(h, w)
            image = cv2.resize(
                cv2.resize(
                    image, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR
                ),
                (w, h),
            )
        for c, box, poly in extract_gt_instances_from_label(
            _label_for_image(path), w, h
        ):
            crop = crop_mask_guided_roi_rgb(
                image, box, polygon_xy=poly, bg_alpha=1.0 if raw else 0.35
            )
            relative = compute_geom_features(box, w, h)
            shape = compute_intrinsic_mask_geom_features(box, polygon_xy=poly)
            alt = perturbed_view(image, box, poly, num * 23 + c) if perturb else None
            yield crop, relative, shape, c, alt


class Views(Dataset):
    def __init__(self, samples, arm, train):
        self.samples, self.arm, self.train = samples, arm, train

    def __len__(self):
        return len(self.samples)

    def view(self, im):
        if self.train:
            im = np.rot90(im, random.randrange(4))
            if random.random() < 0.5:
                im = im[:, ::-1]
            if random.random() < 0.5:
                im = im[::-1]
            im = np.ascontiguousarray(im)
            if self.arm in ("R3", "R4", "R5"):
                # Zoom out only. Keep all object pixels within the 224 canvas.
                edge = random.randint(180, 224)
                small = cv2.resize(im, (edge, edge), interpolation=cv2.INTER_AREA)
                im = np.full_like(im, 114)
                space = 224 - edge
                y = x = space // 2
                if self.arm in ("R4", "R5"):
                    x, y = random.randint(0, space), random.randint(0, space)
                im[y : y + edge, x : x + edge] = small
                if random.random() < 0.35:
                    dim = random.randint(144, 200)
                    im = cv2.resize(
                        cv2.resize(im, (dim, dim), interpolation=cv2.INTER_AREA),
                        (224, 224),
                    )
        x = (
            torch.tensor(np.ascontiguousarray(im), dtype=torch.float32).permute(2, 0, 1)
            / 255
        )
        if self.train:
            x = (x * random.uniform(0.88, 1.12) + random.uniform(-0.03, 0.03)).clamp(
                0, 1
            )
        return (x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(
            IMAGENET_STD
        )[:, None, None]

    def __getitem__(self, idx):
        im, rel, shape, y, alt = self.samples[idx]
        if self.train and alt is not None and random.random() < 0.5:
            im, shape = alt
        g = {"relative": rel, "none": np.zeros_like(rel), "shape": shape}[
            GEOMETRY[self.arm]
        ]
        x = self.view(im)
        if self.train and self.arm == "R5":
            x = torch.stack([x, self.view(im)])
        return x, g, y


def loss_for(net, criterion, x, g, y):
    if x.ndim == 4:
        return criterion(net(x, g), y)
    logits = net(x.flatten(0, 1), g.repeat_interleave(2, 0))
    p = logits.float().view(-1, 2, logits.shape[-1]).softmax(-1).clamp_min(1e-8)
    m = p.mean(1, keepdim=True)
    js = (p * (p.log() - m.log())).sum(-1).mean()
    return criterion(logits, y.repeat_interleave(2)) + 0.5 * js


def train(data, arm, seed, folder, device="cuda:0", epochs=25):
    import yaml

    names = yaml.safe_load(data.read_text())["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(21)]
    folder.mkdir(parents=True, exist_ok=True)
    best, last = folder / "best.pt", folder / "last.pt"
    paths = {
        r: sorted(
            (data.parent / x).resolve()
            for x in (data.parent / (r + ".txt")).read_text().splitlines()
        )
        for r in ("train", "val")
    }
    if set(paths["train"]) & set(paths["val"]):
        raise ValueError("Training and validation overlap")
    import hashlib

    digest = hashlib.sha256(
        b"".join((data.parent / f"{r}.txt").read_bytes() for r in ("train", "val"))
    ).hexdigest()
    config = (arm, seed, epochs, digest)
    state = None
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["config"] != config or not best.exists():
            raise ValueError("Incompatible ROI resume")
        if state["epoch"] == epochs:
            return best
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr, va = [
        Views(
            list(
                examples(
                    paths[k],
                    arm == "R0_LOW",
                    k == "train" and arm in ("R4", "R5"),
                    arm == "R0_RAW",
                )
            ),
            arm,
            k == "train",
        )
        for k in ("train", "val")
    ]
    train_loader = DataLoader(tr, batch_size=32, shuffle=True, num_workers=2)
    valid_loader = DataLoader(va, batch_size=32, num_workers=2)
    net = ROIFineGrainedClassifier(pretrained=state is None, dropout=0.30).to(device)
    weights = _hard_class_weights(np.array([r[3] for r in tr.samples]), names).to(
        device
    )
    crit = ClassBalancedFocalLoss(weights, gamma=1.5, label_smoothing=0.03)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-6)
    top = -1
    start = 0
    if state:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        top, start = state["top"], state["epoch"]
        if "rng" in state:
            torch.set_rng_state(state["rng"])
            if device.startswith("cuda"):
                torch.cuda.set_rng_state(state["gpu_rng"], device)
    for epoch in range(start, epochs):
        net.train()
        for x, g, y in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_for(net, crit, x.to(device), g.to(device), y.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            acc = sum(
                (net(x.to(device), g.to(device)).argmax(1).cpu() == y).sum().item()
                for x, g, y in valid_loader
            ) / len(va)
        print(arm, seed, epoch + 1, "val_gt_roi_acc", acc, flush=True)
        record = {
            "model": net.state_dict(),
            "config": config,
            "epoch": epoch + 1,
            "val_gt_roi_acc": acc,
            "seed": seed,
        }
        if acc >= top:
            top = acc
            torch.save(record, best.with_suffix(".partial"))
            best.with_suffix(".partial").replace(best)
        torch.save(
            dict(
                **record,
                top=top,
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state(device)
                if device.startswith("cuda")
                else None,
            ),
            last.with_suffix(".partial"),
        )
        last.with_suffix(".partial").replace(last)
    return best
