"""Validate and reuse complete inference batches in the original validation order."""

import shutil
from pathlib import Path

import numpy as np
import torch


class ContinueLoader:
    """Consume previously processed batches, preserving rectangular batch geometry."""

    def __init__(self, loader, validator, paths, source, target, seen, n):
        self.loader = loader
        self.dataset = loader.dataset
        self.validator = validator
        self.paths = paths
        self.source = Path(source)
        self.target = Path(target)
        self.seen = seen
        self.batch_size = loader.batch_size
        if n <= 0 or n % self.batch_size or n >= len(self.dataset):
            raise ValueError("Resume from a proper prefix ending at a full batch")
        self.n = n

    def __len__(self):
        return len(self.loader) - self.n // self.batch_size

    def __iter__(self):
        for idx, batch in enumerate(self.loader):
            if idx * self.batch_size >= self.n:
                yield batch
                continue
            v = self.validator
            batch = v.preprocess_targets(batch)
            if len(batch["im_file"]) != self.batch_size:
                raise ValueError("Invalid earlier batch")
            for i, raw in enumerate(batch["im_file"]):
                path = Path(raw).resolve()
                key = self.paths[str(path)]
                f = self.source / f"{len(self.seen):05}.npz"
                gt = v._prepare_batch(i, batch)
                y = gt["cls"].cpu().numpy().reshape(-1)
                with np.load(f, allow_pickle=False) as z:
                    if str(z["key"]) != key:
                        raise ValueError("Validation order changed")
                    np.testing.assert_array_equal(z["input_hw"], batch["img"].shape[2:])
                    np.testing.assert_array_equal(z["gt"], y)
                    np.testing.assert_allclose(
                        z["gt_boxes"], gt["bboxes"].cpu().numpy(), rtol=0, atol=1e-4
                    )
                    cls, conf = z["cls"], z["conf"]
                    if not np.isfinite(conf).all() or len(cls) != len(conf):
                        raise ValueError("Invalid cached outputs")
                    stats = {
                        "target_cls": y,
                        "target_img": np.unique(y),
                        "pred_cls": cls.astype("float32"),
                        "conf": conf,
                        "im_name": path.name,
                    }
                    for col, field in [("tp", "box"), ("tp_m", "mask")]:
                        iou = z[field]
                        if (
                            iou.shape != (len(y), len(cls))
                            or not np.isfinite(iou).all()
                        ):
                            raise ValueError("Bad IoU array")
                        stats[col] = v.match_predictions(
                            torch.tensor(cls), torch.tensor(y), torch.tensor(iou)
                        ).numpy()
                    v.metrics.update_stats(stats)
                v.seen += 1
                self.seen.append(key)
                shutil.copyfile(f, self.target / f.name)
        if len(self.seen) < self.n:
            raise ValueError("Incomplete prefix")
