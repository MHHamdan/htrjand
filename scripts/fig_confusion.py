#!/usr/bin/env python3
"""Character confusions of the HTR-JAND Student over whole test sets (IAM and RIMES).

    python scripts/fig_confusion.py     # -> docs/figures/confusion.{pdf,png,svg}, confusion.json

Source: the seed-1 Student decoded with the combined character LM (results/<SEED1[ds]['lm']>_test_preds.tsv),
aligned line by line to the reference with the unit-cost Levenshtein alignment of refined_figs_common.align.
Rows: reference character; columns: emitted character; ∅ marks a deletion (column) or an insertion (row).
Correct characters are not drawn. Shown: the K characters involved in most errors, by corpus.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_figs_common as C  # noqa: E402

fk, S = C.figkit()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

K = 16
NULL = "∅"
SHOW = ("iam", "rimes")


def confusions(ds):
    rows = C.read_tsv(os.path.join(C.RES, f"{C.SEED1[ds]['lm']}_test_preds.tsv"))
    pairs, n_ref, n_ok = Counter(), 0, 0
    for r in rows:
        for op, a, b in C.align(r["ref"], r["hyp"]):
            n_ref += op != "I"
            if op == "=":
                n_ok += 1
            else:
                pairs[(a or NULL, b or NULL)] += 1
    return pairs, n_ref, n_ok, len(rows)


def lab(c):
    return "␣" if c == " " else c


def main():
    S.use_style(S.FONT_PT["small"])
    W = S.IEEE["text"]
    fig, axes = plt.subplots(1, len(SHOW), figsize=(W * S.MM, 92 * S.MM),
                             gridspec_kw=dict(wspace=0.22, left=0.05, right=0.93, top=0.9, bottom=0.1))
    cmap = LinearSegmentedColormap.from_list("e", [S.tint(S.PALETTE["red_strong"], 0.12), S.PALETTE["red_strong"]])
    out, vmax = {}, 1
    data = {ds: confusions(ds) for ds in SHOW}
    for ds in SHOW:
        vmax = max(vmax, max(data[ds][0].values()))
    for ax, ds in zip(axes, SHOW):
        pairs, n_ref, n_ok, n_lines = data[ds]
        inv = Counter()
        for (a, b), n in pairs.items():
            if a != NULL:
                inv[a] += n
            if b != NULL:
                inv[b] += n
        chars = [c for c, _ in inv.most_common(K)]
        rows_ = chars + [NULL]
        cols_ = chars + [NULL]
        M = np.zeros((len(rows_), len(cols_)))
        for (a, b), n in pairs.items():
            if a in rows_ and b in cols_:
                M[rows_.index(a), cols_.index(b)] = n
        im = ax.imshow(np.ma.masked_where(M == 0, M), cmap=cmap, norm=LogNorm(1, vmax), aspect="equal",
                       interpolation="nearest")
        for i in range(len(rows_)):
            for j in range(len(cols_)):
                if M[i, j] >= 3:
                    ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=4.6,
                            color="white" if M[i, j] > vmax ** 0.6 else S.INK)
        ax.set_xticks(range(len(cols_)), [lab(c) for c in cols_], family="DejaVu Sans")
        ax.set_yticks(range(len(rows_)), [lab(c) for c in rows_], family="DejaVu Sans")
        ax.tick_params(length=0, labelsize=S.FONT_PT["small"])
        ax.set_xticks(np.arange(-0.5, len(cols_)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows_)), minor=True)
        ax.grid(which="minor", color=S.PALETTE["neutral"], lw=0.25)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(0.3); s.set_color(S.MUTED)
        ax.set_xlabel("emitted character  (∅: deleted)")
        ax.set_ylabel("reference character  (∅: inserted)")
        tot = sum(pairs.values())
        shown = int(M.sum())
        ax.set_title(f"{C.NAMES[ds]}: {n_lines:,} test lines, {tot:,} character errors "
                     f"({100 * shown / tot:.0f} % in this matrix)", fontsize=S.FONT_PT["small"], pad=4)
        top = pairs.most_common(8)
        out[ds] = dict(source=f"{C.SEED1[ds]['lm']}_test_preds.tsv", lines=n_lines, ref_chars=n_ref, correct=n_ok,
                       errors=tot, shown=shown, chars=chars,
                       top=[dict(ref=a, hyp=b, n=n) for (a, b), n in top])
    cax = fig.add_axes([0.945, 0.25, 0.012, 0.5])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.3)
    cax.set_title("count", fontsize=S.FONT_PT["tiny"], pad=3)
    json.dump(out, open(os.path.join(C.OUT, "confusion.json"), "w"), ensure_ascii=False, indent=1)
    S.save(fig, os.path.join(C.OUT, "confusion"), formats=("pdf", "png", "svg"), dpi=400)
    for ds in SHOW:
        print(ds, out[ds]["errors"], out[ds]["top"][:6])


if __name__ == "__main__":
    main()
