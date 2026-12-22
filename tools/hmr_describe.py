"""Development-only scale audit, crop inspection and paired uncertainty."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_roi_v2_train_and_eval import _label_for_image
from hmr_replay import _sha256
from PIL import Image, ImageDraw, ImageFont

from coffee_detector.auliya_roi_classifier import extract_gt_instances_from_label


def describe(root, dest):
    data = root / "dev"
    stats = []
    hashed = {}
    for role in ("train", "val"):
        for item in (data / f"{role}.txt").read_text().splitlines():
            path = data / item
            with Image.open(path) as rgb:
                w, h = rgb.size
            hashed.setdefault(_sha256(path), set()).add(role)
            for c, (x, y, r, b), _ in extract_gt_instances_from_label(
                _label_for_image(path), w, h
            ):
                side = max(r - x, b - y)
                stats.append(
                    [
                        role,
                        c,
                        w,
                        h,
                        side,
                        side * 640 / max(w, h),
                        side * 1280 / max(w, h),
                    ]
                )
    table = pd.DataFrame(
        stats,
        columns=[
            "role",
            "label",
            "width",
            "height",
            "long_px",
            "long_640",
            "long_1280",
        ],
    )
    table.to_csv(dest / "scale.csv", index=False)
    print("Identical files across splits", sum(len(x) > 1 for x in hashed.values()))
    v = table.query('role=="val" and label<18')
    print(len(v), v[["long_px", "long_640"]].quantile([0.1, 0.5, 0.9]))
    print(table.groupby(["role", "width", "height"]).size())
    print("local", v[v.label < 3][["long_px", "long_640"]].median())
    sheet = Image.new("RGB", (752, 1110), "#f6f6f0")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    draw.text(
        (20, 16), "Fold A  /  Pemeriksaan crop prediksi", font=title, fill="#173c36"
    )
    draw.text(
        (20, 52),
        "Contoh pertama dengan IoU ≥ 0,50 per kelas acuan. Kotak dan mask tetap.",
        font=font,
        fill="#293b3b",
    )
    for j, name in enumerate(["RGB asli", "Mask pada RGB asli", "Mask pada RGB 640"]):
        draw.text((20 + j * 244, 90), name, font=font, fill="#173c36")
    found = set()
    for path in sorted((root / "cache/hm_iso").glob("*.npz")):
        with np.load(path) as r:
            valid = r["conf"] >= 0.05
            for i, c in enumerate(r["gt"]):
                if c not in (0, 1, 2, 10) or c in found or not valid.any():
                    continue
                iou = r["box"][i, valid]
                if iou.max() < 0.5:
                    continue
                found.add(c)
                y = 120 + [1, 0, 2, 10].index(c) * 246
                for j, key in enumerate(["raw", "orig", "low"]):
                    sheet.paste(
                        Image.fromarray(r[key][iou.argmax()]).resize((218, 218)),
                        (20 + j * 244, y),
                    )
                draw.text(
                    (20, y + 219),
                    {
                        0: "Biji berlubang lebih dari satu",
                        1: "Biji berlubang satu",
                        2: "Biji bertutul",
                        10: "Biji normal",
                    }[c],
                    font=font,
                    fill="#173c36",
                )
        if len(found) == 4:
            break
    if len(found) != 4:
        raise RuntimeError("Fewer than four examples")
    sheet.save(dest / "roi_diagnostics.png")


def paired(dest, folder):
    rng = np.random.default_rng(26019)
    with np.load(folder / "top1.npz") as sample:
        ids = sample["images"]
    mult = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000)
    deltas = {}
    for tag in ["top1", "orig_55", "low_55", "raw_55", "orig_100"]:
        all_f = []
        for path in sorted(folder.glob(tag + "*.npz")):
            with np.load(path) as data:
                if not np.array_equal(ids, data["images"]):
                    raise ValueError("Different image ordering")
                totals = (
                    mult @ data["stats"].reshape(len(ids), -1).astype(float)
                ).reshape(-1, 3, 18)
                den = totals[:, 1] + totals[:, 2]
                f1 = np.divide(
                    2 * totals[:, 0], den, out=np.full_like(den, np.nan), where=den > 0
                )
                all_f.append(np.nanmean(f1, axis=1))
        assert len(all_f) == (1 if tag == "top1" else 3)
        deltas[tag] = np.mean(all_f, axis=0)
    table = []
    for b in ["top1", "low_55", "raw_55", "orig_100"]:
        x = 100 * (deltas["orig_55"] - deltas[b])
        table.append(["orig_55", b, *np.percentile(x, [2.5, 97.5])])
    pd.DataFrame(table, columns=["a", "b", "lower_pp", "upper_pp"]).to_csv(
        dest / "bootstrap.csv", index=False
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    dest = root / "report"
    dest.mkdir(exist_ok=True)
    describe(root, dest)
    folder = root / "scores/hm_iso"
    if (folder / "summary.csv").is_file():
        paired(dest, folder)
