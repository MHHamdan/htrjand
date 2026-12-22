#!/usr/bin/env python3
"""Attention over IAM test lines with the Student's greedy CTC emissions placed at their frames.

    CUDA_VISIBLE_DEVICES=0 python scripts/attention_activations.py   # results/attention_student_iam_test.npz
    python scripts/fig_attention_lines.py                            # -> docs/figures/attention_lines.{pdf,png,svg}

Lines (rule, no visual choice): among the stored handwritten lines of attention_activations.py, excluding the
printed form header (1531) and the attention-figure line (1849), the lowest, median and highest greedy CER.
Per line: the input, the MHSA weight each key frame receives (mean over query frames on ink), the Proxima weights,
and each greedy emission at its frame (red: substituted or inserted). Frame f covers pixels [8f, 8f + 8).
"""
import os
import sys

import editdistance
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_figs_common as C  # noqa: E402

fk, S = C.figkit()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RED = S.PALETTE["red_strong"]
EXCLUDE = (1531, 1849)


def main():
    z = np.load(os.path.join(C.RES, "attention_student_iam_test.npz"), allow_pickle=True)
    gt = C.test_gt("iam")
    idx = sorted({int(k.split("_")[0]) for k in z.files} - set(EXCLUDE))
    cer = {i: editdistance.eval(gt[i], str(z[f"{i}_hyp"])) / len(gt[i]) for i in idx}
    order = sorted(idx, key=lambda i: (cer[i], i))
    pick = [order[0], order[len(order) // 2], order[-1]]

    S.use_style(S.FONT_PT["small"])
    W = S.IEEE["text"]
    fig = plt.figure(figsize=(W * S.MM, 104 * S.MM))
    outer = fig.add_gridspec(len(pick), 1, hspace=0.42, left=0.085, right=0.92, top=0.965, bottom=0.03)
    cm_m = LinearSegmentedColormap.from_list("m", ["white", S.OKABE_ITO["purple"]])
    cm_p = LinearSegmentedColormap.from_list("p", ["white", S.OKABE_ITO["green"]])
    for r, i in enumerate(pick):
        img = 255 - C.test_image("iam", i)
        Wm, p = z[f"{i}_mha"], z[f"{i}_prox"]
        lo, hi = (int(v) for v in z[f"{i}_ink"])
        recv = Wm[lo:hi].mean(0)
        cols = np.where((255 - img).max(0) > 40)[0]
        f0, f1 = max(cols[0] // 8 - 2, 0), min(cols[-1] // 8 + 3, Wm.shape[0])
        emit, ops, hyp = z[f"{i}_emit"], list(z[f"{i}_ops"]), str(z[f"{i}_hyp"])
        flags = [op for op, _, _ in ops if op != "D"]
        assert len(flags) == len(emit) == len(hyp), (i, len(flags), len(emit), len(hyp))
        g = outer[r].subgridspec(4, 1, height_ratios=[3.2, 0.55, 0.55, 0.9], hspace=0.0)
        ax = fig.add_subplot(g[0])
        ax.imshow(img[:, f0 * 8: f1 * 8], cmap="gray", vmin=0, vmax=255, aspect="auto", extent=(f0, f1, 1, 0))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"IAM test line {i}   reference: “{gt[i]}”   greedy CER {100 * cer[i]:.1f} %",
                     fontsize=S.FONT_PT["small"], loc="left", pad=2)
        for k, (cm, v, name) in enumerate(((cm_m, recv, "MHSA"), (cm_p, p, "Proxima"))):
            b = fig.add_subplot(g[1 + k], sharex=ax)
            b.imshow((v / v[f0:f1].max())[None, f0:f1], aspect="auto", cmap=cm, vmin=0, vmax=1,
                     extent=(f0, f1, 1, 0), interpolation="nearest")
            b.set_yticks([0.5], [name], fontsize=S.FONT_PT["tiny"]); b.tick_params(length=0)
            b.set_xticks([])
        e = fig.add_subplot(g[3], sharex=ax)
        e.set_ylim(0, 1); e.axis("off")
        for (f, _), ch, fl in zip(emit, hyp, flags):
            e.text(f + 0.5, 0.45, "␣" if ch == " " else ch, ha="center", va="center", fontsize=S.FONT_PT["tiny"],
                   color=RED if fl in "SI" else S.INK, family="DejaVu Sans")
        e.text(f0 - 0.5, 0.45, "greedy CTC", ha="right", va="center", fontsize=S.FONT_PT["tiny"], color=S.MUTED)
        for a in (ax,):
            for s in a.spines.values():
                s.set_visible(True); s.set_linewidth(0.3); s.set_color(S.MUTED)
    for k, (cm, name) in enumerate(((cm_m, "MHSA"), (cm_p, "Proxima"))):
        cax = fig.add_axes([0.935 + 0.03 * k, 0.38, 0.012, 0.24])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm), cax=cax)
        cb.set_ticks([0, 1], labels=["0", "max"] if k else ["", ""]); cb.outline.set_linewidth(0.3)
        cax.set_title(name, fontsize=S.FONT_PT["tiny"], pad=3, rotation=90, va="bottom")
    fig.text(0.957, 0.35, "weight,\nper line", ha="center", va="top", fontsize=S.FONT_PT["tiny"], color=S.MUTED)
    S.save(fig, os.path.join(C.OUT, "attention_lines"), formats=("pdf", "png", "svg"), dpi=400)
    print("attention_lines:", [(i, round(100 * cer[i], 1)) for i in pick])


if __name__ == "__main__":
    main()
