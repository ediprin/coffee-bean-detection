"""Re-evaluate fixed YOLO confidence on archived candidates from actual Fold A validation."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_bc_eval import aligned, fixed_predictions, system
from hmr_bc_stats import paired
from hmr_score import OLD, ROIFineGrainedClassifier, _sha256, cached, fuse, infer, v2


def main(root):
    torch.set_num_threads(1)
    d = root / "bc/results/fold_a"
    d.mkdir(exist_ok=True, parents=True)
    i, paths, rows = cached(root / "cache/hm_iso")
    assert (
        i["detector"] == v2.T1_HAAR_SHA and i["policy"] == "ISO" and i["count"] == 119
    )
    prev = pd.read_csv(root / "scores/hm_iso/summary.csv").set_index("tag")
    records = [system(d, "top1", rows)]
    pairs = aligned(rows).rename(columns={"pred": "top1"})
    for seed in range(3):
        file = root / f"roi{seed}.pt"
        ref = json.loads(
            (
                OLD / f"seed_{seed}" / v2.ROI_V2_ARM / "evaluation_grid2/summary.json"
            ).read_text()
        )
        assert ref["roi_v2_ckpt_sha256"] == _sha256(file)
        net = ROIFineGrainedClassifier(pretrained=False)
        net.load_state_dict(
            torch.load(file, map_location="cpu", weights_only=False)["model"]
        )
        net = net.eval().to(memory_format=torch.channels_last)
        for mode in ("orig", "raw"):
            probs, _ = infer(paths, net, mode, "relative", "cpu")
            scored = list(fuse(rows, probs, 0.55))
            fixed = fixed_predictions(rows, scored)
            for key, condition in [(mode, scored), ("fixed_" + mode, fixed)]:
                tag = f"{key}_s{seed}"
                rec = system(d, tag, condition)
                if key == mode:
                    old = prev.loc[f"{mode}_55_s{seed}"]
                    for field in [
                        "macro_f1",
                        "correct",
                        "correct_local",
                        "found",
                        "unmatched",
                        "mask18",
                    ]:
                        if not np.isclose(old[field], rec[field], atol=0.0001):
                            raise ValueError((field, old[field], rec[field]))
                else:
                    assert (
                        rec["found"] == records[0]["found"]
                        and rec["unmatched"] == records[0]["unmatched"]
                    )
                records.append(rec)
                matched = aligned(condition)
                assert matched[["image", "gt", "cls"]].equals(
                    pairs[["image", "gt", "cls"]]
                )
                pairs[tag] = matched.pred
                print(
                    tag, rec["macro_f1"], rec["correct"], rec["unmatched"], flush=True
                )
    t = pd.DataFrame(records)
    t.to_csv(d / "runs.csv", index=False)
    t["tag"] = t.tag.str.replace(r"_s[012]$", "", regex=True)
    t.groupby("tag").mean().to_csv(d / "means.csv")
    pairs.to_csv(d / "pairs.csv", index=False)
    out = []
    paired(
        d,
        [
            ("fixed_orig", "top1"),
            ("fixed_raw", "top1"),
            ("orig", "fixed_orig"),
            ("raw", "fixed_raw"),
        ],
        out,
    )
    pd.DataFrame(
        out,
        columns=[
            "arm",
            "reference",
            "metric",
            "delta_pp",
            "lo_pp",
            "hi_pp",
            "seed0",
            "seed1",
            "seed2",
        ],
    ).to_csv(d / "paired.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
