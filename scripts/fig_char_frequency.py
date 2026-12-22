#!/usr/bin/env python3
"""Character frequencies of the training transcriptions, per corpus.

    python scripts/fig_char_frequency.py     # -> docs/figures/char_frequency.{pdf,png,svg}, char_frequency.json

Counts every character of the training split of each corpus archive (Saint Gall: the normalized training
labels the HTR-JAND Student is trained on). Top: total count over the five corpora (log scale), coloured by
character class. Bottom: share of each character's occurrences contributed by each corpus (blank = absent).
Characters are grouped by class and sorted by code point inside a class.
"""
import json
import os
import sys
import unicodedata
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_figs_common as C  # noqa: E402

fk, S = C.figkit()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OK = S.OKABE_ITO
CLASSES = [("space", OK["black"]), ("lowercase", OK["blue"]), ("uppercase", OK["sky"]), ("digit", OK["green"]),
           ("punctuation / symbol", OK["orange"]), ("accented / other letter", OK["vermillion"])]


def cls(c):
    if c == " ":
        return "space"
    if c.isascii() and c.islower():
        return "lowercase"
    if c.isascii() and c.isupper():
        return "uppercase"
    if c.isascii() and c.isdigit():
        return "digit"
    if unicodedata.category(c)[0] in "PSZN":
        return "punctuation / symbol"
    return "accented / other letter"


def main():
    per = {ds: Counter("".join(C.train_gt(ds))) for ds in C.CORPORA}
    tot = Counter()
    for c in per.values():
        tot.update(c)
    order = [k for k, _ in CLASSES]
    chars = sorted(tot, key=lambda c: (order.index(cls(c)), ord(c)))
    n = len(chars)
    counts = np.array([tot[c] for c in chars])
    share = np.array([[per[ds][c] / tot[c] for c in chars] for ds in C.CORPORA])
    json.dump(dict(n_chars=n, total=int(counts.sum()), per_corpus_chars={ds: len(per[ds]) for ds in C.CORPORA},
                   per_class={k: int(sum(tot[c] for c in chars if cls(c) == k)) for k in order},
                   chars={c: dict(total=tot[c], **{ds: per[ds][c] for ds in C.CORPORA}) for c in chars}),
              open(os.path.join(C.OUT, "char_frequency.json"), "w"), ensure_ascii=False, indent=1)

    S.use_style(S.FONT_PT["small"])
    W = S.IEEE["text"]
    fig = plt.figure(figsize=(W * S.MM, 78 * S.MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.08, left=0.075, right=0.995, top=0.90, bottom=0.07)
    ax = fig.add_subplot(gs[0])
    col = dict(CLASSES)
    x = np.arange(n)
    ax.bar(x, counts, width=0.82, color=[col[cls(c)] for c in chars], lw=0)
    ax.set_yscale("log")
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylabel("Occurrences (training)")
    ax.tick_params(axis="x", which="both", length=0, labelbottom=False)
    ax.grid(axis="y", lw=0.3, color=S.PALETTE["neutral"])
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=c, label=f"{k} ({sum(1 for ch in chars if cls(ch) == k)})") for k, c in CLASSES],
              ncol=6, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=S.FONT_PT["small"],
              handlelength=1.0, columnspacing=1.2)
    bx = fig.add_subplot(gs[1], sharex=ax)
    cmap = LinearSegmentedColormap.from_list("share", [S.tint(OK["blue"], 0.08), OK["blue"]])
    m = np.ma.masked_where(share == 0, share)
    im = bx.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                   extent=(-0.5, n - 0.5, len(C.CORPORA) - 0.5, -0.5))
    bx.set_yticks(range(len(C.CORPORA)), [C.NAMES[ds] for ds in C.CORPORA])
    bx.set_xticks(x, ["␣" if c == " " else c for c in chars], fontsize=5.6, family="DejaVu Sans")
    bx.tick_params(axis="x", length=0, pad=1.5)
    bx.tick_params(axis="y", length=0)
    for k in range(1, len(C.CORPORA)):
        bx.axhline(k - 0.5, color="white", lw=0.6)
    cax = fig.add_axes([0.875, 0.93, 0.085, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1], labels=["0", "1"])
    cb.outline.set_linewidth(0.3)
    cax.set_title("corpus share", fontsize=S.FONT_PT["tiny"], pad=2)
    S.save(fig, os.path.join(C.OUT, "char_frequency"), formats=("pdf", "png", "svg"), dpi=400)
    print(f"{n} characters; per corpus", {ds: len(per[ds]) for ds in C.CORPORA})


if __name__ == "__main__":
    main()
