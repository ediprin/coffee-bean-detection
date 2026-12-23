"""Paired post-hoc audit of previously exposed Group A. Never tune on these scores."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_group_a_oneshot_eval import ROI_V2_SHAS, T1_HAAR_SHA
from hmr_score import fuse, match, scores

from coffee_detector.analysis.auliya_robusta_preflight import METADATA_SHA256
from coffee_detector.experiments.prepare_auliya_robusta_frequency import ARCHIVE_SHA256


def check_membership(d, out):
    df = pd.read_csv(d / "split.csv")
    assert not df.duplicated(["image", "gt_index"]).any()
    member = pd.read_csv(d / "membership.csv")
    for k, n in [("train", 676), ("val", 119), ("test", 1351)]:
        part = df[df.split == k]
        assert part.image.nunique() == n and (part.group == "A").eq(k == "test").all()
        if k != "test":
            m = member[member.fold_a_role == k]
            assert sorted(zip(m.image, m.class_id)) == sorted(
                zip(part.image, part.class_id)
            )
    assert df.image.nunique() == df.digest.nunique() == 2146
    assert (df.groupby("digest").split.nunique() == 1).all()
    agg = (
        df[df.class_id < 18]
        .groupby(["split", "variation"])
        .agg(
            photos=("image", "nunique"),
            objects=("image", "size"),
            classes=("class_id", "nunique"),
            median_side640=("longside640", "median"),
            median_area=("area", "median"),
        )
    )
    agg.to_csv(out / "size.csv")
    a = df[df.split == "test"].copy()
    old = pd.read_csv(d / "archive/group_a_top1.csv")
    group = a.merge(old, on=["image", "gt_index", "class_id"], validate="one_to_one")
    assert len(a) == len(old) == len(group) == 1352
    assert np.array_equal(group.primary18, group.class_id < 18)
    return group


def load_native(d, group):
    src = d / "group_a"
    old = json.loads((d / "archive/group_a_summary.json").read_text())
    meta = json.loads((src / "meta.json").read_text())
    c = meta["contract"]
    assert c == old["group_a_contract"]
    assert (
        c["images_archive_sha256"] == ARCHIVE_SHA256
        and c["metadata_sha256"] == METADATA_SHA256
    )
    assert (
        meta["roi_hashes"]
        == old["roi_v2_ckpt_sha256"]
        == {str(s): v for s, v in ROI_V2_SHAS.items()}
    )
    ix = meta["index"]
    assert ix["detector"] == T1_HAAR_SHA == old["t1_haar_sha256"]
    assert ix["split"] == "test" and ix["policy"] == "ISO" and ix["count"] == 1351
    assert (
        ix["size"] == 640
        and ix["batch"] == 4
        and ix["mask_ratio"] == 2
        and ix["agnostic_nms"]
    )
    with np.load(src / "rows.npz", allow_pickle=False) as z:
        rows = [
            {
                f: z[f"{j}_{f}"]
                for f in ("key", "gt", "box", "mask", "cls", "conf", "s1")
            }
            for j in range(ix["count"])
        ]
    keys = [str(row["key"]) for row in rows]
    assert len(set(keys)) == len(keys) and set(group.image) == set(keys)
    base = (
        group.set_index(["image", "gt_index"])
        .loc[[(str(r["key"]), i) for r in rows for i in range(len(r["gt"]))]]
        .reset_index()
    )
    np.testing.assert_array_equal(
        base.class_id, np.concatenate([r["gt"] for r in rows])
    )
    for row in rows:
        valid = row["conf"] >= 0.05
        p = row["s1"]
        assert p.shape == (sum(valid), 21) and np.all(np.isfinite(p))
        if len(p):
            np.testing.assert_allclose(
                p.max(1), row["conf"][valid], atol=1e-5, rtol=1e-5
            )
            np.testing.assert_array_equal(p.argmax(1), row["cls"][valid])
    return ix, rows, base


def read_roi(src, rows, seed):
    with np.load(src / f"roi{seed}.npz", allow_pickle=False) as a:
        if str(a["checkpoint"]) != ROI_V2_SHAS[seed]:
            raise ValueError("Checkpoint mismatch")
        np.testing.assert_array_equal(a["keys"], [str(r["key"]) for r in rows])
        counts = np.array([len(r["s1"]) for r in rows], dtype=int)
        np.testing.assert_array_equal(a["lengths"], counts)
        p = a["probs"]
        if p.shape != (counts.sum(), 21) or (p < 0).any() or not np.isfinite(p).all():
            raise ValueError("Bad probability")
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        return p, str(a["crop_sha256"])


def given_original_scores(rows, new):
    return [dict(r, cls=n["cls"]) for r, n in zip(rows, new, strict=True)]


def decisions(rows):
    pred = []
    for r in rows:
        ii = match(r["box"], r["conf"], 0.25, 0.50)
        pred.extend(
            [int(r["cls"][ii[j]]) if j in ii else 21 for j in range(len(r["gt"]))]
        )
    return np.asarray(pred)


def variants(d, rows, only_native=False):
    yield "native", -1, rows
    if only_native:
        return
    arrays = []
    hashes = set()
    for j in range(3):
        p, h = read_roi(d / "group_a", rows, j)
        arrays.append(p)
        hashes.add(h)
    assert len(hashes) == 1
    ends = np.cumsum([len(r["s1"]) for r in rows])[:-1]
    for seed, p in enumerate([*arrays, np.mean(arrays, axis=0)]):
        combined = list(fuse(rows, np.split(p, ends), 0.55))
        if seed < 3:
            yield "fused_label_only", seed, given_original_scores(rows, combined)
        yield "lin55" if seed < 3 else "ensemble", seed if seed < 3 else -1, combined


def run(d, out, only_native=False):
    out.mkdir(parents=True, exist_ok=True)
    group = check_membership(d, out)
    ix, rows, base = load_native(d, group)
    target = base.class_id.to_numpy()
    main = target < 18
    local = target < 3
    assert main.sum() == 1160 and local.sum() == 194
    native = decisions(rows)
    archive = base.pred_class.fillna(21).astype(int).to_numpy()
    table = base[
        ["image", "gt_index", "class_id", "class_name", "variation", "longside640"]
    ].copy()
    table["archived_top1"] = archive
    print(
        "Native vs archive, decisions different",
        sum(native != archive),
        "of",
        len(native),
        flush=True,
    )
    if np.mean(native != archive) > 0.02:
        raise ValueError("Investigate diverging TOP1")
    agn = scores(rows, agnostic=True)
    print(agn, flush=True)
    detail = []
    classes = []
    subgroups = []
    cms = {}
    for arm, seed, preds in variants(d, rows, only_native):
        pred = decisions(preds)
        y = target == pred
        old = target == native
        tag = arm if seed == -1 else arm + "_s" + str(seed)
        table[tag] = pred
        m, cm, _im, ap = scores(preds)
        if arm == "native":
            assert abs(m["mask18"] - ix["metrics"]["mask_map50_95_18"]) < 0.001
            m.update(agn)
            original = cm
        if arm == "fused_label_only":
            np.testing.assert_array_equal(pred == 21, native == 21)
            np.testing.assert_array_equal(cm[:, 21], original[:, 21])
            assert cm[21].sum() == original[21].sum()
        assert m["correct"] == sum(y & main) and m["found"] == sum((pred < 21) & main)
        assert cm[:21].sum() == 1352
        cms[tag] = cm
        f1 = 2 * cm.diagonal()[:21] / (cm.sum(0)[:21] + cm.sum(1)[:21])
        assert np.isclose(f1[:18].mean(), m["macro_f1"])
        m.update(
            correct21=y.sum(),
            macro21=f1.mean(),
            macro_local=f1[:3].mean(),
            correct_holes=sum(y & (target < 2)),
            total_holes=sum(target < 2),
            gained=sum(main & y & ~old),
            lost=sum(main & old & ~y),
            missed=sum(main & (pred == 21)),
            wrong=sum(main & ~y & (pred < 21)),
            accuracy=sum(main & y) / sum(main),
            archive_disagreements=sum(native != archive),
        )
        detail.append(dict(arm=arm, seed=seed, **m))
        for j in range(21):
            classes.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "id": j,
                    "name": ix["names"][str(j)],
                    "gt": cm[j].sum(),
                    "tp": cm[j, j],
                    "fp": cm[:, j].sum() - cm[j, j],
                    "fn": cm[j].sum() - cm[j, j],
                    "missed": cm[j, 21],
                    "f1": f1[j],
                    "mask_ap": ap[j],
                }
            )
        for label, subset in [
            ("V1", base.variation == "V1"),
            ("V2", base.variation == "V2"),
            ("holes", target < 2),
            ("local", local),
            ("beans", target < 12),
            ("husk", target >= 12),
        ]:
            idx = np.asarray(subset) & main
            totals = np.bincount(target[idx], minlength=18)
            tp = np.bincount(target[idx], y[idx], minlength=18)
            subgroups.append(
                {
                    "group": label,
                    "arm": arm,
                    "seed": seed,
                    "n": idx.sum(),
                    "classes": (totals > 0).sum(),
                    "correct": sum(idx & y),
                    "matched": sum(idx & (pred < 21)),
                    "accuracy": y[idx].mean(),
                    "macro_recall": (tp[totals > 0] / totals[totals > 0]).mean(),
                    "gained": sum(idx & y & ~old),
                    "lost": sum(idx & old & ~y),
                }
            )
        print(
            tag,
            m["correct"],
            round(m["macro_f1"], 5),
            round(m["mask18"], 5),
            flush=True,
        )
    df = pd.DataFrame(detail)
    df.to_csv(out / "group_a.csv", index=False)
    df.drop(columns=["seed"]).groupby("arm", sort=False).mean().to_csv(
        out / "group_a_mean.csv"
    )
    pd.DataFrame(subgroups).to_csv(out / "group_a_subgroups.csv", index=False)
    pd.DataFrame(classes).to_csv(out / "group_a_classes.csv", index=False)
    np.savez_compressed(out / "group_a_confusion.npz", **cms)
    table.to_csv(out / "group_a_objects.csv", index=False)
    if not only_native:
        assert len(df) == 8
        assert np.allclose(
            df[df.arm == "lin55"].correct - ((native == target) & main).sum(),
            (df.gained - df.lost)[df.arm == "lin55"],
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "--native-only" in sys.argv)
