"""Stage 11: check the ITA skin-tone proxy against two human raters.

make   (default, once): draw 300 development images, 100 per ITA band (I-II, III-IV, V-VI),
       with a fixed seed; save numbered thumbnail sheets and two blank forms to
       FOR_SKIN_REVIEW/ (next to mpox_out). The key that links image numbers to
       images and ITA values stays in mpox_out/skin_review/skin_review_key.csv.
score  (after both raters are done): read reviews/skin_form_R1.csv and
       reviews/skin_form_R2.csv, then write results/skin_tone_validation.json with
       Cohen's kappa between the raters (Fitzpatrick I-VI, quadratic weights, and the
       three bands) and between each rater and the ITA band.

Each rater works alone: open the sheets, and for every image number write a
Fitzpatrick type 1-6 in the "fitzpatrick" column of their own form. Leave the cell
empty if the skin cannot be judged (too dark, too bright, no normal skin visible).
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from mpoxlodo import io
from mpoxlodo.ita import fitzpatrick_to_band

BANDS = ["I-II", "III-IV", "V-VI"]
REVIEW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reviews")


def make(n_per_band: int, seed: int) -> None:
    key_fn = io.p("skin_review", "skin_review_key.csv")
    if os.path.exists(key_fn):
        print("skin-tone sample exists: kept, so the raters' images stay identical.")
        return
    index = io.load_index()
    dev = index[(index["role"] != "external") & index["ita_band"].isin(BANDS)]
    parts = []
    for b in BANDS:
        pool = dev[dev["ita_band"] == b]
        parts.append(pool.sample(min(n_per_band, len(pool)), random_state=seed))
    smp = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    smp.insert(0, "image_no", np.arange(1, len(smp) + 1))
    smp[["image_no", "image_id", "dataset", "label", "ita", "ita_band"]].to_csv(key_fn, index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    dest = os.path.join(os.path.dirname(os.path.abspath(io.p())), "FOR_SKIN_REVIEW")
    os.makedirs(dest, exist_ok=True)
    per_page, cols = 20, 4
    for start in range(0, len(smp), per_page):
        chunk = smp.iloc[start:start + per_page]
        rows = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows))
        for ax in np.ravel(axes):
            ax.axis("off")
        for ax, (_, r) in zip(np.ravel(axes), chunk.iterrows()):
            try:
                ax.imshow(Image.open(r["path"]).convert("RGB"))
            except Exception:
                pass
            ax.set_title(f"Image {r['image_no']:03d}", fontsize=11)
        fig.tight_layout()
        first, last = chunk["image_no"].iloc[0], chunk["image_no"].iloc[-1]
        fig.savefig(os.path.join(dest, f"images_{first:03d}-{last:03d}.png"), dpi=90)
        plt.close(fig)
    form = pd.DataFrame({"image_no": smp["image_no"], "fitzpatrick": ""})
    for r in ("R1", "R2"):
        form.to_csv(os.path.join(dest, f"skin_form_{r}.csv"), index=False)
    with open(os.path.join(dest, "README.txt"), "w") as f:
        f.write(__doc__)
    shutil.make_archive(dest, "zip", dest)
    print(f"skin-tone sample: {len(smp)} images -> {dest}.zip (key kept in skin_review/)")


def score() -> None:
    from sklearn.metrics import cohen_kappa_score
    key_fn = io.p("skin_review", "skin_review_key.csv")
    forms = {r: os.path.join(REVIEW_DIR, f"skin_form_{r}.csv") for r in ("R1", "R2")}
    if not os.path.exists(key_fn) or not all(os.path.exists(f) for f in forms.values()):
        print("skin-tone review not available yet: skipped")
        return
    key = pd.read_csv(key_fn)
    for r, fn in forms.items():
        f = pd.read_csv(fn, keep_default_na=False)
        key = key.merge(f.rename(columns={"fitzpatrick": r}), on="image_no", how="left")
        key[r] = pd.to_numeric(key[r], errors="coerce")
    if key[["R1", "R2"]].notna().sum().min() == 0:
        print("skin-tone forms are empty: skipped")
        return
    both = key.dropna(subset=["R1", "R2"])
    out = {"n_sample": int(len(key)), "n_rated_by_both": int(len(both)),
           "kappa_raters_fst_quadratic": float(cohen_kappa_score(both["R1"].astype(int), both["R2"].astype(int),
                                                                 weights="quadratic"))}
    for r in ("R1", "R2"):
        key[f"{r}_band"] = key[r].map(lambda v: fitzpatrick_to_band(int(v)) if pd.notna(v) else "unknown")
    both = key.dropna(subset=["R1", "R2"])
    out["kappa_raters_bands"] = float(cohen_kappa_score(both["R1_band"], both["R2_band"]))
    for r in ("R1", "R2"):
        sub = key.dropna(subset=[r])
        out[f"kappa_{r}_vs_ita_bands"] = float(cohen_kappa_score(sub[f"{r}_band"], sub["ita_band"]))
        out[f"agreement_{r}_vs_ita_bands"] = float((sub[f"{r}_band"] == sub["ita_band"]).mean())
    with open(io.p("results", "skin_tone_validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="make", choices=["make", "score"])
    ap.add_argument("--per-band", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.per_band, a.seed) if a.mode == "make" else score()
