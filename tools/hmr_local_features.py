"""Contrasts in 16 directions around dark centers. No pixel labels, no fitted threshold."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RADII = (5, 9, 15, 23)
THETA = 2 * np.pi * np.arange(16) / 16
SPOKES = {
    r: np.rint(r * np.c_[np.cos(THETA), np.sin(THETA)]).astype(int) for r in RADII
}


def foreground(im):
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    valid = np.any(im != 114, axis=-1)
    mask = ((gray < 228) & valid).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not shapes or max(map(cv2.contourArea, shapes)) < 0.02 * gray.size:
        mask = valid.astype("uint8")
        if not mask.any():
            mask[:] = 1
        shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(shapes, key=cv2.contourArea)
    mask[:] = 0
    cv2.drawContours(mask, [c], 0, 1, -1)
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    if not mask.any():
        mask[1:-1, 1:-1] = 1
    return gray, mask.astype(bool), cv2.distanceTransform(mask, cv2.DIST_L2, 5), c


def peaks(gray, m, dist, trace=None):
    x = gray.astype("float32")
    x[~m] = np.median(x[m])
    h, w = x.shape
    all_p = []
    for r in RADII:
        center = cv2.GaussianBlur(x, (0, 0), 0.25 * r)
        pad = cv2.copyMakeBorder(center, r, r, r, r, cv2.BORDER_REFLECT_101)
        rays = [pad[r + dy : r + dy + h, r + dx : r + dx + w] for dx, dy in SPOKES[r]]
        score = np.zeros_like(center)
        for v in rays:
            score += v
        score = score / len(rays) - center
        score[dist < r * 0.5] = -np.inf
        maxima = (score == cv2.dilate(score, np.ones((r | 1, r | 1), "uint8"))) & (
            score > 0
        )
        yy, xx = np.where(maxima)
        idx = np.argsort(-score[yy, xx], kind="stable")[:12]
        if not len(idx):
            continue
        yy, xx = yy[idx], xx[idx]
        vals = np.stack([v[yy, xx] for v in rays], axis=1) - center[yy, xx, None]
        if trace is not None:
            trace.append(vals.copy())
        q = np.sort(vals, axis=1)[:, 3]
        harm = np.abs(np.fft.rfft(vals.astype(float), axis=1) / 16)
        all_p.extend(
            zip(
                xx,
                yy,
                np.full(len(idx), r),
                score[yy, xx],
                q,
                vals.std(1),
                harm[:, 1],
                harm[:, 2],
                q - harm[:, 2],
            )
        )
    best = []
    for p in sorted(all_p, key=lambda x: -x[3]):
        if all(
            (p[0] - u[0]) ** 2 + (p[1] - u[1]) ** 2 >= max(p[2], u[2]) ** 2
            for u in best
        ):
            best.append(p)
            if len(best) == 5:
                break
    out = np.zeros((5, 9))
    if best:
        out[: len(best)] = best
    return out, np.asarray(all_p).reshape(-1, 9)


def features(pair):
    im, g = pair
    gray, mask, dist, c = foreground(im)
    a = max(1, cv2.contourArea(c))
    _, _, w, h = cv2.boundingRect(c)
    u, v = sorted(cv2.minAreaRect(c)[1])
    p = cv2.arcLength(c, True)
    values = {"g_rel" + str(i): n for i, n in enumerate(g)}
    values.update(
        g_area=mask.mean(),
        g_extent=a / (w * h),
        g_aspect=u / max(v, 1),
        g_solidity=a / max(cv2.contourArea(cv2.convexHull(c)), 1),
        g_circ=4 * np.pi * a / max(p * p, 1),
        g_depth=dist.max() / np.sqrt(a),
    )
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[mask].astype("float32")
    for name, arr in zip(
        ["mean", "std", 2, 10, 25, 50, 75, 90, 98],
        [
            lab.mean(0),
            lab.std(0),
            *np.percentile(lab, [2, 10, 25, 50, 75, 90, 98], axis=0),
        ],
        strict=True,
    ):
        for channel, x in zip("Lab", arr):
            values[f"g_{channel}_{name}"] = x
    top, candidates = peaks(gray, mask, dist)
    for i, row in enumerate(top):
        for name, v in zip(
            ["i_r", "i_mean", "d_q20", "d_sd", "d_h1", "d_h2", "d_score"],
            row[2:],
            strict=True,
        ):
            values[f"{name}_{i}"] = v
    for name, col in [("i", 3), ("d", 8)]:
        for r in RADII:
            values[f"{name}_best_r{r}"] = candidates[candidates[:, 2] == r, col].max(
                initial=0.0
            )
        for t in (25, 50, 80):
            values[f"{name}_count{t}"] = sum(top[:, col] > t)
    for i, d in enumerate(sorted(top[:, 8], reverse=True)[:3]):
        values[f"d_max{i}"] = d
    return values, top


def run(name, images, geo, d):
    with ThreadPoolExecutor(max_workers=3) as pool:
        feats, coords = zip(*pool.map(features, zip(images, geo, strict=True)))
    df = pd.DataFrame(feats)
    assert np.isfinite(df.to_numpy()).all()
    df.to_csv(d / f"{name}.csv.gz", index=False)
    np.save(d / f"{name}_peaks.npy", np.array(coords, dtype=np.float32))
    print(name, df.shape, flush=True)


def main(b, d, step):
    cv2.setNumThreads(1)
    if step == "gt":
        for group in "BC":
            arr = np.load(b / f"{group}.npy", mmap_mode="r")
            geo = pd.read_csv(b / f"{group}.csv")[
                [f"rel_{i}" for i in range(4)]
            ].to_numpy()
            run(group, arr[:, 2], geo, d)
            run(group + "640", arr[:, 3], geo, d)
    elif step == "det":
        raw = []
        geo = []
        keys = []
        for path in sorted((b / "proposals").glob("*.npz")):
            with np.load(path) as z:
                raw.append(z["raw"])
                geo.append(z["relative"])
                keys.extend(
                    (str(z["key"]), int(j)) for j in np.flatnonzero(z["conf"] >= 0.05)
                )
        assert len(raw) == 420 and len(keys) == sum(map(len, geo))
        pd.DataFrame(keys, columns=["image", "proposal"]).to_csv(
            d / "proposals.csv", index_label="roi"
        )
        run("P", np.concatenate(raw), np.concatenate(geo), d)
    elif step == "low":
        import hmr_bc_proposals as prop

        low = prop.build(b, full_size=True)
        geo = pd.read_csv(d / "P.csv.gz")[[f"g_rel{i}" for i in range(4)]].to_numpy()
        run("P640", low, geo, d)
    else:
        raise ValueError(step)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
