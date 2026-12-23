"""End-to-end replay including missed and unmatched instances and all 21 classes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_complementarity_audit import match
from hmr_convnext_eval import replace_labels
from hmr_integrate_align import verify
from hmr_integrate_capture import HASHES
from hmr_integrate_fit import members
from hmr_score import fuse, scores
from scipy.special import softmax


def get_rows(d, k):
    ix = json.loads((d / (k + ".json")).read_text())
    assert ix["detector"] == HASHES[k] and ix["count"] == 119 and ix["policy"] == "NONE"
    assert (
        ix["agnostic_nms"]
        and ix["mask_ratio"] == 2
        and ix["size"] == 640
        and ix["batch"] == 4
    )
    with np.load(d / (k + "_rows.npz"), allow_pickle=False) as z:
        rows = [
            {
                f: z[f"{i}_{f}"]
                for f in ["key", "gt", "box", "mask", "conf", "cls", "s1"]
            }
            for i in range(119)
        ]
    return ix, rows


def variants(k, rows, calib, logits):
    yield ("native", "none", "none", "native"), rows
    inds = [r["conf"] >= 0.05 for r in rows]
    parts = np.cumsum([int(i.sum()) for i in inds])
    for c in calib.itertuples():
        z = logits[f"{k}_{c.study}_{c.view}_{c.arm}"]
        assert z.shape == (parts[-1], 21)
        yield (c.study, c.view, c.arm, "fixed"), replace_labels(rows, inds, z.argmax(1))
        p = np.split(softmax(z / c.temperature, axis=1), parts[:-1])
        yield (c.study, c.view, c.arm, "lin55"), list(fuse(rows, p, 0.55))


def outcomes(rows, lk):
    guesses = np.full(376, 21, dtype=np.int16)
    for r in rows:
        key = str(r["key"])
        pos = lk[key]
        pairs = match(r["box"], r["conf"], 0.25, 0.5)
        for j, p in pairs.items():
            guesses[pos[j]] = r["cls"][p]
    return guesses


def evaluate(d, out):
    verify(d / "provenance")
    _, val = members(d)
    keys = val.image.unique().tolist()
    positions = val.groupby("image", sort=True).indices
    y = val.class_id.to_numpy()
    assert [int((y < n).sum()) for n in (2, 3, 18, 21)] == [43, 70, 302, 376]
    photos = val.drop_duplicates("image")[["image", "block"]]
    photos.to_csv(out / "photos.csv", index=False)
    main, byclass, arrays, guesses = [], [], {}, {}
    cal = pd.read_csv(out / "calibration.csv", float_precision="round_trip")
    with np.load(out / "logits.npz", allow_pickle=False) as logits:
        for k in HASHES:
            idx, rows = get_rows(d, k)
            order = [str(r["key"]) for r in rows]
            assert sorted(order) == keys
            for r in rows:
                np.testing.assert_array_equal(r["gt"], y[positions[str(r["key"])]])
            for (study, view, arm, rule), new in variants(k, rows, cal, logits):
                tag = f"{k}__{study}__{view}__{arm}__{rule}"
                m, cm, im, ap = scores(new)
                if rule == "native":
                    assert abs(m["mask18"] - idx["metrics"]["mask_map50_95_18"]) < 0.001
                    agn = scores(rows, agnostic=True)
                    base_cm = cm
                if rule == "fixed":
                    assert (
                        np.array_equal(cm[:, 21], base_cm[:, 21])
                        and m["unmatched"] == base_cm[21, :21].sum()
                    )
                    for old, cur in zip(rows, new, strict=True):
                        assert all(
                            old[field] is cur[field]
                            for field in ["box", "mask", "conf"]
                        )
                m.update(agn if rule != "lin55" else scores(new, agnostic=True))
                denom = cm[:21].sum(1) + cm[:, :21].sum(0)
                f1 = 2 * cm.diagonal()[:21] / denom
                assert np.isclose(f1[:18].mean(), m["macro_f1"])
                pred = outcomes(new, positions)
                ok = pred == y
                assert (
                    sum(ok & (y < 18)) == m["correct"]
                    and sum(ok & (y < 3)) == m["correct_local"]
                )
                shared = val.shared.to_numpy()
                m.update(
                    macro21=f1.mean(),
                    macro_beans=f1[:12].mean(),
                    macro_skin=f1[12:18].mean(),
                    macro_local=f1[:3].mean(),
                    macro_holes=f1[:2].mean(),
                    correct_holes=cm.diagonal()[:2].sum(),
                    correct21=ok.sum(),
                    found21=(pred < 21).sum(),
                    correct_unique=(ok & ~shared & (y < 18)).sum(),
                    correct_shared=(ok & shared & (y < 18)).sum(),
                )
                main.append(
                    dict(
                        tag=tag,
                        detector=k,
                        study=study,
                        view=view,
                        arm=arm,
                        rule=rule,
                        **m,
                    )
                )
                for j in range(21):
                    byclass.append(
                        {
                            "tag": tag,
                            "id": j,
                            "name": idx["names"][str(j)],
                            "tp": cm[j, j],
                            "pred": cm[:, j].sum(),
                            "gt": cm[j].sum(),
                            "missed": cm[j, 21],
                            "spurious": cm[21, j],
                            "f1": f1[j],
                            "mask_ap": ap[j],
                        }
                    )
                arrays[tag + "_stats"] = im[np.argsort(order)]
                arrays[tag + "_cm"] = cm
                guesses[tag] = pred
            print("scored", k, flush=True)
    pd.DataFrame(main).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(byclass).to_csv(out / "classes.csv", index=False)
    pd.concat(
        [
            val[["image", "gt", "order", "class_id", "block", "shared"]],
            pd.DataFrame(guesses),
        ],
        axis=1,
    ).to_csv(
        out / "objects.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    np.savez_compressed(out / "statistics.npz", **arrays)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
