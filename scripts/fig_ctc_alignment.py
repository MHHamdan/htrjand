#!/usr/bin/env python3
"""CTC posteriors over frames for one IAM test line, and an animation of the MHSA weights per emission.

    CUDA_VISIBLE_DEVICES=0 python scripts/attention_activations.py   # results/attention_student_iam_test.npz
    python scripts/fig_ctc_alignment.py [--index 193]
    -> docs/figures/ctc_alignment.{pdf,png,svg}          static figure
       docs/figures/attention_animation.gif              one frame per greedy emission

Line: the median-CER line of fig_attention_lines.py (IAM test line 193) unless --index is given.
Static figure: the input; the posterior P(c | frame) of the blank and of every character of the reference or the
greedy output (rows), over the frames on ink; circles mark the greedy CTC path's emissions (red: error).
Animation: for each greedy emission at frame t, the MHSA weights of query t over all key frames, drawn under the
input, and the transcription emitted so far. Frame f covers pixels [8f, 8f + 8).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_figs_common as C  # noqa: E402

fk, S = C.figkit()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from htrjand import data as D  # noqa: E402

RED = S.PALETTE["red_strong"]
RUN = "ft_iam_c128_student_kd_s1"


def load(i):
    import torch
    ck = torch.load(os.path.join(C.ROOT, "runs", RUN, "best.pth"), map_location="cpu", weights_only=False)
    tok = D.Tokenizer(ck["charset"])
    z = np.load(os.path.join(C.RES, "attention_student_iam_test.npz"), allow_pickle=True)
    ops = list(z[f"{i}_ops"])
    return dict(tok=tok, lp=z[f"{i}_lp"], W=z[f"{i}_mha"], emit=z[f"{i}_emit"], hyp=str(z[f"{i}_hyp"]),
                flags=[op for op, _, _ in ops if op != "D"], img=255 - C.test_image("iam", i), gt=C.test_gt("iam")[i])


def span(img, T):
    cols = np.where((255 - img).max(0) > 40)[0]
    return max(cols[0] // 8 - 2, 0), min(cols[-1] // 8 + 3, T)


def static(i, d):
    tok, lp, emit, hyp, flags, img = d["tok"], d["lp"], d["emit"], d["hyp"], d["flags"], d["img"]
    T = lp.shape[0]
    f0, f1 = span(img, T)
    chars = sorted(set(d["gt"]) | set(hyp), key=lambda c: (c != " ", c))
    ids = [tok.BLANK] + [tok.char_to_index[c] for c in chars]
    P = np.exp(lp[f0:f1, ids]).T
    labels = ["blank"] + ["␣" if c == " " else c for c in chars]
    S.use_style(S.FONT_PT["small"])
    W = S.IEEE["text"]
    fig = plt.figure(figsize=(W * S.MM, (34 + 2.6 * len(ids)) * S.MM))
    g = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.18 * len(ids)], hspace=0.04, left=0.06, right=0.93, top=0.93,
                         bottom=0.06)
    ax = fig.add_subplot(g[0])
    ax.imshow(img[:, f0 * 8: f1 * 8], cmap="gray", vmin=0, vmax=255, aspect="auto", extent=(f0, f1, 1, 0))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"IAM test line {i}   reference: “{d['gt']}”   greedy CTC: “{hyp}”", fontsize=S.FONT_PT["small"],
                 loc="left", pad=2)
    bx = fig.add_subplot(g[1], sharex=ax)
    cm = LinearSegmentedColormap.from_list("p", ["white", S.OKABE_ITO["blue"]])
    im = bx.imshow(P, aspect="auto", cmap=cm, vmin=0, vmax=1, interpolation="nearest",
                   extent=(f0, f1, len(ids) - 0.5, -0.5))
    for (f, a), ch, fl in zip(emit, hyp, flags):
        r = labels.index("␣" if ch == " " else ch)
        bx.plot(f + 0.5, r, "o", ms=2.6, mfc="none", mec=RED if fl in "SI" else S.INK, mew=0.5)
    bx.set_yticks(range(len(ids)), labels, family="DejaVu Sans", fontsize=S.FONT_PT["tiny"])
    bx.tick_params(length=0)
    bx.set_xlabel("frame (8 px each)")
    for a in (ax, bx):
        for s in a.spines.values():
            s.set_visible(True); s.set_linewidth(0.3); s.set_color(S.MUTED)
    cax = fig.add_axes([0.945, 0.2, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.3)
    cax.set_title("P(c | frame)", fontsize=S.FONT_PT["tiny"], pad=3)
    S.save(fig, os.path.join(C.OUT, "ctc_alignment"), formats=("pdf", "png", "svg"), dpi=400)


def animation(i, d):
    from PIL import Image
    img, Wm, emit, hyp, flags = d["img"], d["W"], d["emit"], d["hyp"], d["flags"]
    T = Wm.shape[0]
    f0, f1 = span(img, T)
    cm = LinearSegmentedColormap.from_list("m", ["white", S.OKABE_ITO["purple"]])
    S.use_style(8.0)
    frames = []
    for k, (t, _) in enumerate(emit):
        fig = plt.figure(figsize=(8.0, 2.2), dpi=110)
        g = fig.add_gridspec(3, 1, height_ratios=[3, 0.7, 0.9], hspace=0.05, left=0.02, right=0.98, top=0.86, bottom=0.04)
        ax = fig.add_subplot(g[0])
        ax.imshow(img[:, f0 * 8: f1 * 8], cmap="gray", vmin=0, vmax=255, aspect="auto", extent=(f0, f1, 1, 0))
        ax.axvspan(t, t + 1, color=RED, alpha=0.35, lw=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"HTR-JAND Student, IAM test line {i}: MHSA weights of the query frame emitting “{hyp[k]}”",
                     fontsize=8, loc="left")
        w = Wm[t, f0:f1]
        bx = fig.add_subplot(g[1], sharex=ax)
        bx.imshow((w / w.max())[None], aspect="auto", cmap=cm, vmin=0, vmax=1, extent=(f0, f1, 1, 0))
        bx.axvline(t + 0.5, color=RED, lw=0.8)
        bx.set_xticks([]); bx.set_yticks([])
        cx = fig.add_subplot(g[2]); cx.axis("off"); cx.set_xlim(0, 1)
        done = hyp[:k]
        cx.text(0.0, 0.5, "emitted: " + done, fontsize=9, va="center", family="DejaVu Sans Mono", color=S.INK)
        cx.text(0.0, 0.5, " " * len("emitted: " + done) + hyp[k], fontsize=9, va="center", family="DejaVu Sans Mono",
                color=RED if flags[k] in "SI" else S.OKABE_ITO["blue"], fontweight="bold")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    out = os.path.join(C.OUT, "attention_animation.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * 6, duration=220, loop=0, optimize=True)
    frames[len(frames) // 2].save(os.path.join(C.OUT, "attention_animation_frame.png"))
    return out, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=193)
    a = ap.parse_args()
    d = load(a.index)
    assert len(d["flags"]) == len(d["emit"]) == len(d["hyp"])
    static(a.index, d)
    print("ctc_alignment + animation:", animation(a.index, d))


if __name__ == "__main__":
    main()
