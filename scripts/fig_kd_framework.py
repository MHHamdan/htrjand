#!/usr/bin/env python3
"""Teacher-Student knowledge distillation framework of HTR-JAND (training time).

    python scripts/verify_architecture.py     # shapes, parameter counts and train_args from the real checkpoints
    python scripts/fig_kd_framework.py        # -> docs/figures/kd_framework.{pdf,png,svg}

Every number is read from docs/figures/architecture_shapes.json (Teacher c128_syn_teacher_s1, distilled
Student c128_student_kd_s1 and its train_args); thumbnails are IAM test line 0 and synthetic line 4 (the
dataset-samples line), both archive inputs.
"""
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_figs_common as C  # noqa: E402

fk, S = C.figkit()
OK = S.OKABE_ITO
COL = dict(data=OK["sky"], tea=S.PALETTE["gray_2"], stu=OK["blue"], loss=OK["vermillion"], aux=OK["orange"])
SYNTH = os.path.join(C.ROOT, "synth", "synth_120k_128x1632.hdf5")


def crop(img, margin=10):
    cols, rows = np.where(img.max(0) > 40)[0], np.where(img.max(1) > 40)[0]
    if len(cols) == 0:
        return img
    return img[max(rows[0] - margin // 2, 0): rows[-1] + margin // 2, max(cols[0] - margin, 0): cols[-1] + margin]


def rgb(img):
    return np.dstack([255 - img] * 3).astype(np.uint8)


def main():
    A = json.load(open(os.path.join(C.OUT, "architecture_shapes.json")))
    te, st = A["teacher"], A["student_parent_kd"]
    ta = st["train_args"]
    tc, sc = te["cfg"], st["cfg"]
    T, V = st["frames"], st["vocab_incl_blank"]
    assert te["frames"] == T, "Teacher and Student frame counts differ"
    tau, (a0, a1), (g0, g1), dlt, (r0, r1) = ta["tau"], ta["alpha"], ta["gamma"], ta["aux_weight"], ta["synth_ratio"]
    fmt = lambda v: f"{v:g}"  # noqa: E731

    W, H, fs = S.IEEE["text"], 74.0, 6.6
    dg = fk.Diagram(W, H, font_size=fs)
    sub = 5.4
    # ---------------------------------------------------------------- batch
    real = [rgb(crop(C.test_image(ds, i))) for ds, i in (("iam", 22), ("rimes", 22), ("bentham", 65))]
    with h5py.File(SYNTH) as f:
        syn = rgb(crop(f["train"]["dt"][4]))
    bw = 30.0
    dg.panel(1.0, 12.0, 35.0, 58.0, COL["data"], fill=0.06)
    dg.text(18.5, 66.5, "Training batch", weight="bold")
    def thumb(img, ytop, hmax=5.2):
        h = min(bw * img.shape[0] / img.shape[1], hmax)
        w = h * img.shape[1] / img.shape[0]
        dg.image(img, 18.5 - w / 2, ytop - h, w, h, border=S.MUTED, lw=0.3)
        return ytop - h
    y = 63.0
    for im in real:
        y = thumb(im, y) - 1.6
    dg.text(18.5, y - 1.2, "real lines, five corpora", size=sub)
    y = thumb(syn, y - 5.5, hmax=6.0)
    dg.text(18.5, y - 2.8, "synthetic lines", size=sub)
    dg.text(18.5, y - 6.6, f"share $r_s(e)$: {fmt(r0)} → {fmt(r1)}", size=sub, color=S.MUTED)
    dg.text(18.5, 16.5, f"input {C.test_image('iam', 0).shape[0]} × {C.test_image('iam', 0).shape[1]} px", size=sub,
            color=S.MUTED)
    bx = 36.0
    # ---------------------------------------------------------------- networks
    tb = dg.box(44.0, 47.0, 62.0, 19.0, "Teacher (frozen)",
                f"{len(tc['channels'])} × [gated conv → BN → ReLU → pool → SE], {tc['channels'][0]}–{tc['channels'][-1]} ch\n"
                f"{tc['lstm_layers']} × BiLSTM ({tc['lstm_hidden']} per direction)\n"
                f"Combined Attention (MHSA + Proxima), {tc['heads']} heads\n"
                f"{te['params_deployed']:,} parameters",
                color=COL["tea"], fill=0.10, sub_size=sub, title_weight="bold")
    sb = dg.box(44.0, 16.0, 62.0, 19.0, "Student (trained)",
                f"{len(sc['channels'])} × [gated conv → BN → ReLU → pool → SE], {sc['channels'][0]}–{sc['channels'][-1]} ch\n"
                f"{sc['lstm_layers']} × BiLSTM ({sc['lstm_hidden']} per direction)\n"
                f"Combined Attention (MHSA + Proxima), {sc['heads']} head\n"
                f"{st['params_deployed']:,} parameters at inference",
                color=COL["stu"], fill=0.10, sub_size=sub, title_weight="bold")
    dg.arrow((bx, 52.0), (bx + 4.0, 52.0), (bx + 4.0, tb.c[1]), (tb.x, tb.c[1]))
    dg.arrow((bx, 30.0), (bx + 4.0, 30.0), (bx + 4.0, sb.c[1]), (sb.x, sb.c[1]))
    # ---------------------------------------------------------------- logits and softened posteriors
    zt = dg.box(110.0, 51.5, 20.0, 10.0, "$z_T$", f"{T} × {V}", color=COL["tea"], fill=0.04, sub_size=sub)
    zs = dg.box(110.0, 20.5, 20.0, 10.0, "$z_S$", f"{T} × {V}", color=COL["stu"], fill=0.04, sub_size=sub)
    dg.arrow(tb.e, zt.west)
    dg.arrow(sb.e, zs.west)
    dg.text(120.0, 64.5, "stop-gradient", size=sub, color=S.MUTED, style="italic")
    pt = dg.box(134.0, 51.5, 20.0, 10.0, "$P_T^{\\tau}$", f"softmax($z_T$/τ)", color=COL["tea"], fill=0.04, sub_size=sub)
    dg.arrow(zt.e, pt.west)
    # ---------------------------------------------------------------- losses
    kd = dg.box(158.0, 36.0, 22.0, 13.0, "$\\mathcal{L}_{\\mathrm{KD}}$", f"τ² KL($P_T^{{\\tau}}$ ‖ $P_S^{{\\tau}}$)\nmean over frames",
                color=COL["loss"], fill=0.10, sub_size=sub)
    ctc = dg.box(158.0, 19.5, 22.0, 12.0, "$\\mathcal{L}_{\\mathrm{CTC}}$", "on $z_S$ and labels $y$", color=COL["loss"], fill=0.10,
                 sub_size=sub)
    aux = dg.box(124.0, 3.5, 56.0, 11.0, "$\\mathcal{L}_{\\mathrm{aux}}$: CTC on an auxiliary head",
                 "linear head on the Student's CNN columns,\nremoved at inference", color=COL["aux"], fill=0.10, sub_size=sub,
                 ls=(0, (3, 1.6)))
    dg.arrow(pt.e, (169.0, pt.c[1]), (169.0, kd.y1))
    dg.arrow(zs.e, (140.0, zs.c[1]), (140.0, kd.c[1]), (kd.x, kd.c[1]))
    dg.text(141.0, 44.5, f"softmax($z_S$/τ)", size=sub, color=S.MUTED, ha="left")
    dg.arrow((140.0, zs.c[1]), ctc.west)
    dg.arrow((sb.c[0], sb.y), (sb.c[0], aux.c[1]), aux.west)
    # ---------------------------------------------------------------- objective
    dg.text(44.0, 9.5, f"$\\mathcal{{L}} = \\alpha\\,\\mathcal{{L}}_{{\\mathrm{{CTC}}}} + \\gamma\\,\\mathcal{{L}}_{{\\mathrm{{KD}}}} + \\delta\\,\\mathcal{{L}}_{{\\mathrm{{aux}}}}$",
            ha="left", size=fs + 0.4)
    dg.text(44.0, 4.0, f"α: {fmt(a0)} → {fmt(a1)},  γ: {fmt(g0)} → {fmt(g1)} (linear in epoch),  δ = {fmt(dlt)},  τ = {fmt(tau)}",
            ha="left", size=sub, color=S.MUTED)
    dg.text(1.0, 6.0, f"Both networks emit {T} frames:\nno logit interpolation.", ha="left", size=sub, color=S.MUTED)
    dg.save(os.path.join(C.OUT, "kd_framework"), formats=("pdf", "png", "svg"), dpi=400)
    print("kd_framework:", dict(T=T, V=V, teacher=te["params_deployed"], student=st["params_deployed"], tau=tau))


if __name__ == "__main__":
    main()
