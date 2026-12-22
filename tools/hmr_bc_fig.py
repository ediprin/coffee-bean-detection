"""Representative pairs selected evenly across the range of accepted texture matches."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(b):
    d = b / "results"
    src = pd.read_csv(d / "similarities.csv")
    short = (
        src[(src.texture_corr >= 0.9) & (src.mae <= 10)]
        .sort_values("texture_corr")
        .reset_index(drop=True)
    )
    inventory = pd.read_csv(d / "roi_inventory.csv")
    names = json.loads((b / "pilot_contract.json").read_text())["names"]
    full = {g: np.load(b / f"{g}.npy", mmap_mode="r") for g in "BC"}

    def crop(index):
        if index < len(full["B"]):
            return full["B"][index, 2]
        return full["C"][index - len(full["B"]), 2]

    fig = plt.figure(figsize=(10, 10.6), facecolor="#faf9f5")
    fig.text(
        0.055,
        0.947,
        "Kemiripan objek antara latih dan validasi",
        fontsize=21,
        weight="bold",
        color="#123f39",
    )
    fig.text(
        0.055,
        0.913,
        "Fold A  /  Enam contoh dari 105 pasangan yang memenuhi kedua ambang",
        fontsize=12,
        color="#50625d",
    )
    used = []
    for j, pos in enumerate(np.linspace(0, len(short) - 1, 6).round().astype(int)):
        row = short.iloc[pos]
        x = 0.055 + 0.46 * (j % 2)
        y = 0.663 - 0.262 * (j // 2)
        for i, k in enumerate(["candidate", "query"]):
            ax = fig.add_axes((x + i * 0.206, y, 0.194, 0.185))
            ax.imshow(crop(int(row[k])))
            ax.set_axis_off()
            ax.set_title(
                ["Latih", "Validasi"][i] + "  ·  " + inventory.loc[row[k], "group"],
                fontsize=11,
                color="#18584b",
                weight="bold",
                pad=5,
            )
        desc = names[int(row.q_label)].replace("_", " ").capitalize()
        fig.text(x, y - 0.023, desc, fontsize=10.6, weight="bold", color="#203e3c")
        fig.text(
            x,
            y - 0.042,
            (
                f"Korelasi {row.texture_corr:.3f}    /    Galat RGB {row.mae:.2f}"
            ).replace(".", ","),
            fontsize=10,
            color="#53605d",
        )
        used.append(row)
    fig.text(
        0.055,
        0.047,
        "Pemilihan merata menurut peringkat korelasi tekstur. Identitas fisik biji belum diketahui.",
        fontsize=10.5,
        color="#304e49",
    )
    fig.savefig(d / "Pasangan_Fold_A.png", dpi=145)
    plt.close(fig)
    pd.DataFrame(used).to_csv(d / "pairs_shown.csv", index=False)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
