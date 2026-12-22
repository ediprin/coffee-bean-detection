"""Compare unattenuated replays against archived pre-correction object labels."""

import sys
from pathlib import Path

import pandas as pd
import torch
from auliya_group_a_oneshot_eval import ROI_V2_SHAS
from hmr_score import OLD, ROIFineGrainedClassifier, _sha256, cached, fuse, infer, match


def compare(root, dest):
    _, paths, rows = cached(root / "cache/hm_iso")
    summary = []
    for seed in range(3):
        ck = root / f"roi{seed}.pt"
        if _sha256(ck) != ROI_V2_SHAS[seed]:
            raise ValueError("Checkpoint mismatch")
        net = ROIFineGrainedClassifier(pretrained=False).eval()
        net.load_state_dict(
            torch.load(ck, map_location="cpu", weights_only=False)["model"]
        )
        probs, _ = infer(paths, net, "raw", "relative", "cpu")
        result = []
        for r in fuse(rows, probs, 0.55):
            pairs = match(r["box"], r["conf"], 0.25, 0.5)
            for i, c in enumerate(r["gt"]):
                k = pairs.get(i)
                result.append(
                    [
                        str(r["key"]),
                        i,
                        c,
                        -1 if k is None else r["cls"][k],
                        0 if k is None else r["conf"][k],
                    ]
                )
        keys = ["image", "gt_index", "class_id"]
        new = pd.DataFrame(result, columns=keys + ["raw_class", "raw_conf"])
        old = pd.read_csv(
            next((OLD / f"seed_{seed}").glob("*/evaluation_grid2/lin_55_instances.csv"))
        )
        joined = old.merge(new, on=keys, validate="one_to_one")
        if len(joined) != len(old) or len(joined) != len(new):
            raise ValueError("Missing annotations")
        delta = (joined.pred_conf.fillna(0) - joined.raw_conf).abs()
        summary.append(
            [
                seed,
                len(joined),
                (joined.pred_class.fillna(-1) != joined.raw_class).sum(),
                delta.max(),
                delta.mean(),
            ]
        )
        joined.to_csv(dest / f"comparison_seed_{seed}.csv", index=False)
        print(summary[-1], flush=True)
    pd.DataFrame(
        summary,
        columns=[
            "seed",
            "objects",
            "different_classes_or_matches",
            "max_abs_score_difference",
            "mean_abs_score_difference",
        ],
    ).to_csv(dest / "comparison.csv", index=False)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
