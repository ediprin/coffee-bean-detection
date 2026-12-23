"""Paired scoring of the factorial arms. No labels are consulted to select a model or cutoff."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_eval import detection_rows, replace_labels
from hmr_convnext_models import SEEDS, SPLITS
from hmr_convnext_stats import paired_data
from hmr_local_stats import cm_for, counts, reduce_metrics
from hmr_score import match, scores

CONTRASTS = [
    ("SGL", "SG"),
    ("SGL", "SG37"),
    ("SGL", "S"),
    ("SL", "S"),
    ("SGL", "SL"),
    ("SGL", "GL"),
    ("SGL", "SGU"),
    ("SGL", "SGI"),
    ("SG", "S"),
    ("SL_color", "SGL"),
    ("SL_color", "S_color"),
    ("SGL", "res_hhl"),
    ("SGL", "res_lhh"),
    ("SGL", "res_hlh"),
    ("SGL", "res_lll"),
    ("S", "S640"),
]
THS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
MEASURES = ("macro18", "mean_f1_holes")


def labels(roi, values):
    assert roi.min() >= -1 and roi.max() < len(values)
    return np.r_[values, 21][roi]


def mapping(rows, keys, flags, threshold):
    rec = []
    off = 0
    for i, (r, keep) in enumerate(zip(rows, flags, strict=True)):
        ids = np.full(len(keep), -1)
        ids[keep] = np.arange(keep.sum()) + off
        off += keep.sum()
        m = match(r["box"], r["conf"], threshold, 0.5)
        taken = set(m.values())
        assert len(taken) == len(m)
        for j, c in enumerate(r["gt"]):
            rec.append((keys[i], int(c), int(ids[m[j]]) if j in m else -1))
        for k in np.flatnonzero(r["conf"] >= threshold):
            if k not in taken:
                rec.append((keys[i], 21, int(ids[k])))
    t = pd.DataFrame(rec, columns=["image", "class_id", "roi"])
    assert (t.roi >= 0).sum() == sum((r["conf"] >= threshold).sum() for r in rows)
    return t


def effects(t, pred_by_trial, context, reps=5000):
    arms = list(pred_by_trial[0])
    pairs = [(a, b) for a, b in CONTRASTS if a in arms and b in arms]
    y = t.class_id.to_numpy()
    raw = np.array(
        [paired_data(y, t.block90, [rec[k] for k in arms]) for rec in pred_by_trial]
    )
    nr, na, nb, width = raw.shape
    full = reduce_metrics(raw.sum(2))
    mat = raw.transpose(2, 0, 1, 3).reshape(nb, -1)
    rng = np.random.default_rng(261223)
    draw = {m: [] for m in MEASURES}
    for start in range(0, reps, 80):
        weight = rng.exponential(size=(min(80, reps - start), nb))
        v = reduce_metrics((weight @ mat).reshape(-1, nr, na, width))
        for metric in MEASURES:
            draw[metric].append(v[metric].mean(1))
    result = []
    for metric in MEASURES:
        z = np.concatenate(draw[metric])
        for a, b in pairs:
            i, j = arms.index(a), arms.index(b)
            ds = 100 * (full[metric][:, i] - full[metric][:, j])
            lo, hi = np.quantile(100 * (z[:, i] - z[:, j]), [0.025, 0.975])
            result.append(
                dict(
                    **context,
                    model=a,
                    ref=b,
                    metric=metric,
                    blocks=nb,
                    trials=nr,
                    wins=int((ds > 0).sum()),
                    delta_pp=ds.mean(),
                    low_pp=lo,
                    high_pp=hi,
                )
            )
    return result


def main(root, out, with_low):
    d, o = root / "inputs", root / "results"
    tab = pd.read_csv(d / "patterns.csv")
    blocks = pd.read_csv(d / "photo_blocks.csv").set_index("image").block90
    fold_info = pd.read_csv(d / "cv5_membership.csv.gz")
    pd.testing.assert_frame_equal(
        fold_info[["id", "image", "class_id"]], tab[["id", "image", "class_id"]]
    )
    joint_blocks = fold_info.block.to_numpy()
    assert len(np.unique(joint_blocks)) == 325
    seen = set(tab.loc[tab.cluster90.isin([1109, 1112]), "image"])
    assert len(seen) == 20
    rows, valid = detection_rows(d, "fixed", 0)
    keys = pd.read_csv(d / "assignment.csv").image.drop_duplicates().to_numpy()
    props = pd.read_csv(d / "base_proposals.csv")
    np.testing.assert_array_equal(
        props.image, np.repeat(keys, [m.sum() for m in valid])
    )
    np.testing.assert_array_equal(
        props.proposal, np.concatenate([np.flatnonzero(m) for m in valid])
    )
    maps = {th: mapping(rows, keys, valid, th) for th in THS}
    paired = (
        pd.read_csv(d / "fixed_BC_pred.csv.gz").query("seed==0").reset_index(drop=True)
    )
    for col in ["image", "class_id", "roi"]:
        np.testing.assert_array_equal(paired[col], maps[0.25][col])
    tasks = {
        "det_BC": paired,
        "gt_BC": tab.query('group=="C"'),
        "gt_CB": tab.query('group=="B"'),
        "blocked": tab,
    }

    def read(k):
        with np.load(out / (k + ".npz"), allow_pickle=False) as z:
            return dict(z)

    ridge = read("core_0")
    if with_low:
        ridge.update(read("resolution_0"))
    models = {"ridge": [ridge], "mlp": [read(f"mlp_{k}") for k in SEEDS]}
    shuffle = read("shuffle_0")
    orig = pd.read_csv(o / "transfer_summary.csv")
    all_m = []
    contrasts = []
    transitions = []
    by_class = []
    curve = []
    permutations = []
    print("agnostic", scores(rows, agnostic=True), flush=True)
    (out / "agnostic.json").write_text(
        json.dumps(scores(rows, agnostic=True), indent=2) + "\n"
    )
    for head, trialdata in models.items():
        for task, t in tasks.items():
            inputs = (
                [(f"cv{k}", trial) for k in SPLITS for trial in trialdata]
                if task == "blocked"
                else [(task, trial) for trial in trialdata]
            )
            t = t.copy()
            t["block90"] = joint_blocks if task == "blocked" else t.image.map(blocks)
            assert not t.block90.isna().any()
            batches = []

            def align(v, t=t, task=task):
                return labels(t.roi.to_numpy(), v) if task == "det_BC" else v

            for tag, trial in inputs:
                batches.append(
                    {
                        k.split("__")[1]: align(v)
                        for k, v in trial.items()
                        if k.startswith(tag + "__")
                    }
                )
            subsets = {"all": np.ones(len(t), bool)}
            if task != "gt_CB":
                subsets["without20"] = ~t.image.isin(seen).to_numpy()
            for subset, sel in subsets.items():
                meta = {"head": head, "task": task, "subset": subset}
                y = t.class_id.to_numpy()[sel]
                trials = [{k: v[sel] for k, v in b.items()} for b in batches]
                assert np.all(np.bincount(y, minlength=22)[:18] > 0)
                for rep, rec in enumerate(trials):
                    for name, p in rec.items():
                        cm = cm_for(y, p)
                        m = counts(cm)
                        assert not cm[21, 21]
                        if task == "det_BC" and subset == "all":
                            raw = inputs[rep][1][task + "__" + name]
                            st, cm2, _, _ap = scores(replace_labels(rows, valid, raw))
                            np.testing.assert_array_equal(cm, cm2)
                            m["mask18"] = st["mask18"]
                            m["box21"] = st["box21"]
                            for th, mp in maps.items():
                                pre = labels(mp.roi.to_numpy(), raw)
                                curve.append(
                                    dict(
                                        head=head,
                                        rep=rep,
                                        model=name,
                                        threshold=th,
                                        **counts(cm_for(mp.class_id.to_numpy(), pre)),
                                    )
                                )
                        all_m.append(dict(**meta, rep=rep, model=name, **m))
                        if head == "ridge" and task != "blocked":
                            for c in range(21):
                                gt = cm[c].sum()
                                pr = cm[:, c].sum()
                                tp = cm[c, c]
                                by_class.append(
                                    dict(
                                        **meta,
                                        model=name,
                                        cls=c,
                                        gt=gt,
                                        pred=pr,
                                        tp=tp,
                                        f1=2 * tp / (gt + pr) if gt + pr else np.nan,
                                    )
                                )
                    for a, b in CONTRASTS:
                        if a not in rec or b not in rec:
                            continue
                        hit = rec[a] == y
                        ref = rec[b] == y
                        for group, keep in [
                            ("all18", y < 18),
                            ("holes", y < 2),
                            ("other16", (y >= 2) & (y < 18)),
                            ("one", y == 1),
                            ("multi", y == 0),
                        ]:
                            transitions.append(
                                dict(
                                    **meta,
                                    rep=rep,
                                    model=a,
                                    ref=b,
                                    group=group,
                                    n=int(sum(keep)),
                                    gain=int(sum(keep & hit & ~ref)),
                                    loss=int(sum(keep & ref & ~hit)),
                                )
                            )
                contrasts.extend(effects(t[sel], trials, meta))
                if head == "ridge" and task != "blocked":
                    for tag, values in shuffle.items():
                        if tag.startswith(task + "__"):
                            permutations.append(
                                dict(
                                    **meta,
                                    draw=tag.split("__")[1],
                                    **counts(cm_for(y, align(values)[sel])),
                                )
                            )
                print(head, task, subset, len(trials), flush=True)
    metrics = pd.DataFrame(all_m)
    summary = (
        metrics.drop(columns="rep")
        .groupby(["task", "head", "subset", "model"])
        .mean()
        .reset_index()
    )
    for task in ("det_BC", "gt_BC", "gt_CB"):
        for head in models:
            old = orig.loc[
                (orig.task == ("fixed" if task == "det_BC" else task))
                & (orig["head"] == head)
            ].set_index("arm")
            cur = summary.loc[
                (summary.task == task)
                & (summary["head"] == head)
                & (summary.subset == "all")
            ].set_index("model")
            for a, b in [
                ("S", "S"),
                ("SGL", "S_GID"),
                ("SG37" if head == "ridge" else "SG", "S_G"),
            ]:
                for m in ["correct", "macro18", "mean_f1_holes", "correct_holes"] + (
                    ["mask18"] if task == "det_BC" else []
                ):
                    np.testing.assert_allclose(
                        cur.loc[a, m], old.loc[b, m], atol=1e-9, rtol=0
                    )
    data = {
        "summary": summary,
        "runs": metrics,
        "paired": pd.DataFrame(contrasts),
        "changes": pd.DataFrame(transitions),
        "classes": pd.DataFrame(by_class),
        "thresholds": pd.DataFrame(curve),
        "permutations": pd.DataFrame(permutations),
    }
    for f, v in data.items():
        v.to_csv(out / (f + ".csv"), index=False)
    print("historical controls and confusion matrices verified", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--core-only" not in sys.argv)
