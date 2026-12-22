#!/usr/bin/env python3
"""Sample lines of the five corpora and of the synthetic lines, as the network sees them.

    python scripts/fig_dataset_samples.py     # -> docs/figures/dataset_samples.{pdf,png,svg}

Selection rule (no visual choice): for each corpus, the test line whose reference length is closest to the
median test reference length (ties: lowest index); for the synthetic archive, the first line of at least
25 characters. Images are the 128x1632 archive inputs (inverted back to dark ink), cropped to the ink span.
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_figs_common as C  # noqa: E402

fk, S = C.figkit()
import matplotlib.pyplot as plt  # noqa: E402

SYNTH = os.path.join(C.ROOT, "synth", "synth_120k_128x1632.hdf5")
SCRIPT = dict(iam="modern English", rimes="modern French", bentham="English, 18th–19th c.",
              saintgall="Latin, 9th c.", washington="English, 18th c.")


def ink_crop(img, margin=12):
    cols = np.where(img.max(0) > 40)[0]
    rows = np.where(img.max(1) > 40)[0]
    if len(cols) == 0:
        return img
    c0, c1 = max(cols[0] - margin, 0), min(cols[-1] + margin, img.shape[1])
    r0, r1 = max(rows[0] - margin // 2, 0), min(rows[-1] + margin // 2, img.shape[0])
    return img[r0:r1, c0:c1]


def pick(ds):
    gt = C.test_gt(ds)
    lens = np.array([len(g) for g in gt])
    med = np.median(lens)
    i = int(np.argmin(np.abs(lens - med)))
    return i, gt[i]


def main():
    rows = []
    for ds in C.CORPORA:
        i, ref = pick(ds)
        rows.append((f"{C.NAMES[ds]}", SCRIPT[ds], ink_crop(C.test_image(ds, i)), ref, f"test line {i}"))
    with h5py.File(SYNTH) as f:
        gt = f["train"]["gt"]
        j = next(k for k in range(10000) if len((gt[k].decode() if isinstance(gt[k], bytes) else gt[k])) >= 25)
        ref = gt[j].decode() if isinstance(gt[j], bytes) else gt[j]
        rows.append(("Synthetic", "rendered Wikipedia text", ink_crop(f["train"]["dt"][j]), ref, f"line {j}"))

    W = S.IEEE["column"]
    S.use_style(S.FONT_PT["small"])
    fig = plt.figure(figsize=(W * S.MM, 102 * S.MM))
    n = len(rows)
    top, slot = 0.995, 0.995 / n
    for k, (name, script, img, ref, src) in enumerate(rows):
        y0 = top - (k + 1) * slot
        t = fig.text(0.01, y0 + slot * 0.90, name, fontsize=S.FONT_PT["body"], fontweight="bold", va="center")
        x1 = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x1
        fig.text(x1 + 0.02, y0 + slot * 0.90, script, fontsize=S.FONT_PT["small"], color=S.MUTED, va="center")
        h_frac = slot * 0.58
        aspect = img.shape[1] / img.shape[0]
        w_frac = min(0.98, h_frac * (102 / W) * aspect)
        ax = fig.add_axes([0.01, y0 + slot * 0.24, w_frac, h_frac])
        ax.imshow(255 - img, cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(0.3); s.set_color(S.MUTED)
        fig.text(0.01, y0 + slot * 0.10, f"“{ref}”", fontsize=S.FONT_PT["tiny"], color=S.INK, va="center",
                 family="DejaVu Serif")
    S.save(fig, os.path.join(C.OUT, "dataset_samples"), formats=("pdf", "png", "svg"), dpi=400)
    print("dataset_samples:", [(r[0], r[4], r[3]) for r in rows])


if __name__ == "__main__":
    main()
