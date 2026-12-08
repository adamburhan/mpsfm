"""Method figures from a bundle written by fig_method_data.py: fig_pipeline (overview strip and zoom on one feature)
and fig_factor (factor-graph neighbourhood and the cost of one depth observation). Pure numpy/matplotlib/PIL.

Usage: python scripts/fig_method.py --bundle <out>/<imid>_<p2d> --scene <out> --out <dir> [--labels <d_1> <d_2>]

d_1 is the read at the keypoint (the unimodal depth), d_2 the second mode; rust marks the nearer of the two, blue the
farther. Depths are metres of the laser scan (predicted depth times the per-image scale, times the BA-to-metres
factor) when the record has a reference, else BA units.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullFormatter

NEAR, FAR, MIX, DARK, GREY = "#B5541F", "#22628A", "#7B4B7F", "#1F2A33", "#6B7780"
LIGHT, CAM, MATCH = "#E8ECEF", "#BCC4CA", "#F2C14E"
COST_CLIP = 12.5  # 0.5 * 5^2, when no switch is in range
W, H1, H2 = 6.5, 5.0, 2.6
BOX = dict(fc="white", ec="none", pad=0.6, alpha=0.8)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": DARK, "text.color": DARK, "axes.labelcolor": DARK,
    "xtick.color": DARK, "ytick.color": DARK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def axes_in(fig, x, y, w, h):
    """Axes placed in inches from the bottom-left corner of the figure."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def bare(ax, edge=DARK, lw=0.6):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(edge)
        s.set_linewidth(lw)
    return ax


def components(rec, labels):
    """Per mode index: symbol, label (symbol and surface name) and colour; rust for the nearer mode."""
    near = int(np.argmin(rec["factor"]["modes"]))
    return {k: (f"$d_{k + 1}$", f"$d_{k + 1}$" + (f" {labels[k]}" if labels else ""), NEAR if k == near else FAR)
            for k in (0, 1)}


def units(rec):
    """Factors from prior units and BA units to the plotted depth unit, and its name."""
    u = rec["dump_to_metres"]
    return (rec["prior_to_metres"], u, "m") if u else (rec["depth_scale"], 1.0, "BA units")


def support_text(rec, comp):
    sup = rec["reference"]["supports"]
    if isinstance(sup, int):
        return f"laser scan supports {comp[sup][0]}"
    return "" if sup == "no reference" else "laser scan does not single out one mode"


def place(ax, text, xy, taken, offsets, **kw):
    """Annotation at the first offset (dx, dy, ha, va) whose box stays inside the axes and clear of the boxes taken."""
    r = ax.figure.canvas.get_renderer()
    box = ax.get_window_extent(r)
    for n, (dx, dy, ha, va) in enumerate(offsets + offsets[:1]):
        a = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
        b = a.get_window_extent(r)
        inside = b.x0 >= box.x0 and b.x1 <= box.x1 and b.y0 >= box.y0 and b.y1 <= box.y1
        if n == len(offsets) or (inside and not any(b.overlaps(t) for t in taken)):
            taken.append(b)
            return a
        a.remove()


def mixture_cost(z, modes, sigmas, weights):
    """Max-mixture cost and active component per depth (LogScaledMaxMixDepthErrorCostFunction, s = 0, trivial loss)."""
    wh = (np.log(z)[:, None] - np.log(modes)[None]) / sigmas[None]
    k = np.argmin(wh**2 + 2 * np.log(sigmas / weights)[None], axis=1)
    return 0.5 * wh[np.arange(len(z)), k] ** 2, k


def log_ticks(ax, n):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.spines[["top", "right"]].set_visible(False)


def draw_graph(ax, rec, labels=True):
    """Factors around the landmark: cameras below, landmark above, each factor a dot joined to its variables."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    f = rec["factors"]
    lm = np.array([0.62, 0.86])
    xs = np.linspace(0.32, 0.92, len(f)) if len(f) > 1 else [0.62]
    ms = 17 if labels else 11
    for x, fi in zip(xs, f):
        cam = np.array([x, 0.14])
        side = -1 if x < lm[0] - 1e-6 else 1  # depth factor on the outer side
        for kind, off in (("reprojection", -side), ("depth", side)):
            if not fi[kind]:
                continue
            p = cam + 0.42 * (lm - cam) + [0.045 * off, 0]
            ax.plot(*np.array([cam, p, lm]).T, color=DARK if kind == "reprojection" else GREY, lw=0.6, zorder=1)
            if kind == "reprojection":
                ax.plot(*p, "o", ms=3.5, color=DARK, zorder=3)
                continue
            ex = fi["imid"] == rec["source"]["imid"]
            ax.plot(*p, "o", ms=4.5, mfc="white", mec=MIX if ex else GREY, mew=0.9, zorder=3)
            if not ex:
                continue
            ax.plot(*p, "o", ms=8.5, mfc="none", mec=MIX, mew=0.9, zorder=3)
            if labels:
                ax.text(p[0] - 0.035, p[1] + 0.06, r"$\phi^d_{%d\,j}$" % fi["imid"], color=MIX, ha="right", fontsize=8)
                # the per-image scale is a fixed parameter of the depth factor, not a variable
                sq = np.array([0.12, p[1]])
                ax.plot([sq[0], p[0]], [sq[1], p[1]], color=GREY, lw=0.6, ls=":", zorder=1)
                ax.plot(*sq, "s", ms=5, color=GREY, zorder=3)
                ax.text(sq[0], sq[1] + 0.06, r"$s_{%d}$" % fi["imid"], color=GREY, ha="center", fontsize=8)
                ax.text(sq[0], sq[1] - 0.06, "re-estimated\nbetween rounds", color=GREY, ha="center", va="top",
                        fontsize=6.5, linespacing=1.1)
        ax.plot(*cam, "o", ms=ms, mfc=LIGHT, mec=DARK, mew=0.8, zorder=4)
        if labels:
            ax.text(*cam, r"$C_{%d}$" % fi["imid"], ha="center", va="center", fontsize=7.5, zorder=5)
    ax.plot(*lm, "o", ms=ms, mfc=LIGHT, mec=DARK, mew=0.8, zorder=4)
    if labels:
        ax.text(*lm, r"$\ell_j$", ha="center", va="center", fontsize=8, zorder=5)


def top_down(ax, scene, info):
    """Top-down orthographic view (drops the axis along which the camera centres vary least): points, frustums."""
    R, C = scene["R"], -np.einsum("nji,nj->ni", scene["R"], scene["t"])
    centre = C.mean(0)
    A = np.linalg.svd(C - centre, full_matrices=False)[2][:2]  # the two axes of largest camera spread
    p, c2 = (scene["xyz"] - centre) @ A.T, (C - centre) @ A.T
    lo, hi = np.percentile(p, [2, 98], axis=0)
    keep = np.all((p >= lo) & (p <= hi), axis=1)
    ax.scatter(*p[keep].T, s=0.12, color="#8A949B", alpha=0.7, linewidths=0, rasterized=True)
    L = 0.06 * np.ptp(np.vstack([p[keep], c2]), axis=0).max()
    order = sorted(range(len(C)), key=lambda n: int(scene["ids"][n]) in (info["source"], info["second"]))
    for n in order:  # source and second view drawn last
        i, f, r = int(scene["ids"][n]), A @ R[n][2], A @ R[n][0]
        tri = np.array([c2[n], c2[n] + L * (f + 0.55 * r), c2[n] + L * (f - 0.55 * r)])
        style = ({"fc": DARK, "ec": DARK, "lw": 0.8} if i == info["source"] else
                 {"fill": False, "ec": GREY, "lw": 1.3} if i == info["second"] else
                 {"fill": False, "ec": CAM, "lw": 0.5})
        ax.add_patch(Polygon(tri, closed=True, zorder=3, **style))
    lm = (scene["landmark"] - centre) @ A.T
    ax.plot(*lm, "o", ms=7, mfc="none", mec=MIX, mew=1.2, zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    return lm


def fig_pipeline(rec, arr, scene, info, out, labels):
    comp = components(rec, labels)
    to_prior, _, unit = units(rec)
    fig = plt.figure(figsize=(W, H1))
    ax_ = lambda *b: axes_in(fig, *b)  # noqa: E731
    inch = lambda x, y: (x / W, y / H1)  # noqa: E731
    # overview strip
    steps = ["(i) photographs", "(ii) matches and\npredicted depth", "(iii) bundle adjustment\nwith depth factors",
             "(iv) sparse reconstruction"]
    for x, s in zip([0.75, 2.42, 3.9, 5.55], steps):
        fig.text(*inch(x, 4.95), s, ha="center", va="top")
    for x in (1.5, 3.2, 4.47):
        fig.add_artist(FancyArrowPatch(inch(x, 4.05), inch(x + 0.15, 4.05), arrowstyle="-|>", mutation_scale=7,
                                       color=GREY, lw=0.8, transform=fig.transFigure))
    for n, (k, col) in enumerate([("thumb_4", None), ("thumb_3", None), ("thumb_second", GREY),
                                  ("thumb_source", DARK)]):
        h = 0.95 * scene[k].shape[0] / scene[k].shape[1]
        bare(ax_(0.08 + 0.13 * n, 4.55 - 0.11 * n - h, 0.95, h), col or "white", 1.3 if col else 0.8).imshow(scene[k])
    src, sec = scene["thumb_source"], scene["thumb_second"]
    ids = list(scene["ids"])
    st = src.shape[1] / scene["size"][ids.index(info["source"])][0]
    st2 = sec.shape[1] / scene["size"][ids.index(info["second"])][0]
    gap = src.shape[1] // 30
    pair = np.full((max(src.shape[0], sec.shape[0]), src.shape[1] + gap + sec.shape[1], 3), 255, np.uint8)
    pair[: src.shape[0], : src.shape[1]] = src
    pair[: sec.shape[0], src.shape[1] + gap :] = sec
    h = 1.45 * pair.shape[0] / pair.shape[1]
    ax = ax_(1.7, 4.6 - h, 1.45, h)
    ax.imshow(pair)
    ax.axis("off")
    m = scene["matches"]
    for a in m[np.linspace(0, len(m) - 1, min(30, len(m))).astype(int)] if len(m) else []:
        ax.plot([a[0] * st, a[2] * st2 + src.shape[1] + gap], [a[1] * st, a[3] * st2], color=MATCH, lw=0.3, alpha=0.6)
    for x0, img, col in ((0, src, DARK), (src.shape[1] + gap, sec, GREY)):
        ax.add_patch(Rectangle((x0, 0), img.shape[1] - 1, img.shape[0] - 1, fill=False, ec=col, lw=1.3))
    pd = scene["pred_depth"]
    hd = 0.62 * pd.shape[0] / pd.shape[1]
    bare(ax_(1.7, 4.5 - h - hd, 0.62, hd), DARK, 1.3).imshow(pd, cmap="viridis")
    fig.text(*inch(2.38, 4.5 - h - hd / 2), "predicted depth\nof the source", va="center", fontsize=7, color=GREY)
    draw_graph(ax_(3.38, 3.45, 1.04, 1.15), rec, labels=False)
    ax4 = ax_(4.65, 3.4, 1.8, 1.38)
    lm = top_down(ax4, scene, info)
    # connector strip from the landmark to the zoom
    ax4.apply_aspect()
    lx = fig.transFigure.inverted().transform(ax4.transData.transform(lm))[0]
    fig.add_artist(Rectangle(inch(0.03, 3.33), 6.44 / W, 0.03 / H1, transform=fig.transFigure, color=MIX, alpha=0.35,
                             lw=0))
    fig.add_artist(ConnectionPatch(lm, (lx, 3.36 / H1), "data", "figure fraction", axesA=ax4, color=MIX, lw=0.6,
                                   alpha=0.7, shrinkA=3.5))
    fig.add_artist(Rectangle(inch(0.03, 0.02), 6.44 / W, 3.31 / H1, transform=fig.transFigure, fill=False, ec=LIGHT,
                             lw=1.0))
    for x, t in zip([0.1, 2.68, 4.38], ["(a) Where is the feature?", "(b) What does the second\nhypothesis add?",
                                        "(c) What evidence does\nanother view provide?"]):
        fig.text(*inch(x, 3.25), t, va="top", fontweight="bold")
    top = 2.9  # panel tops
    kp = arr["kp"]
    # (a) source image, RGB crop and depth patch at the sampling resolution of the fit
    small, cs = arr["src_small"], float(arr["src_scale"])
    hs = 2.45 * small.shape[0] / small.shape[1]
    ax_s = bare(ax_(0.1, top - hs, 2.45, hs), DARK, 1.3)
    ax_s.imshow(small)
    ax_s.text(0.02, 0.03, rec["source"]["name"], transform=ax_s.transAxes, fontsize=6.5, color="white")
    crop, (ox, oy) = arr["src_crop"], arr["src_crop_origin"]
    ax_s.add_patch(Rectangle((ox * cs, oy * cs), crop.shape[1] * cs, crop.shape[0] * cs, fill=False, ec="white",
                             lw=0.9))
    ax_c = bare(ax_(0.1, 0.1, 0.95, 0.95))
    ax_c.imshow(crop, extent=(ox, ox + crop.shape[1], oy + crop.shape[0], oy))
    ax_c.plot(*kp, "+", color="white", ms=8, mew=1.1)
    ax_c.set_title("image", pad=2)
    for xa in (ox, ox + crop.shape[1]):
        fig.add_artist(ConnectionPatch((xa * cs, (oy + crop.shape[0]) * cs), (xa, oy), "data", "data", axesA=ax_s,
                                       axesB=ax_c, color=GREY, lw=0.5))
    valid, disk = arr["patch_valid"], arr["patch_disk"]
    (r0, c0), (cw, ch) = arr["patch_origin_cell"], arr["patch_cell_px"]
    ext = (c0 * cw, (c0 + valid.shape[1]) * cw, (r0 + valid.shape[0]) * ch, r0 * ch)
    ax_d = bare(ax_(1.15, 0.1, 0.95, 0.95))
    im = ax_d.imshow(np.where(valid, arr["patch"] * to_prior, np.nan), extent=ext, interpolation="nearest",
                     cmap="viridis")
    for i, j in zip(*np.nonzero(~valid | ~disk)):  # hatched: invalid; veiled: valid but outside the fit's disk
        cell = (ext[0] + j * cw, ext[3] + i * ch)
        ax_d.add_patch(Rectangle(cell, cw, ch, fc="white", ec=GREY, lw=0, hatch="////") if not valid[i, j] else
                       Rectangle(cell, cw, ch, fc="white", alpha=0.55, lw=0))
    ax_d.plot(*kp, "+", color="white", ms=8, mew=1.1)
    ax_d.set_title(f"depth ({cw:.0f} px cells)", pad=2)
    cb = fig.colorbar(im, cax=ax_(2.14, 0.1, 0.06, 0.95))
    cb.ax.yaxis.set_major_locator(MaxNLocator(3))
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.set_label(f"[{unit}]", fontsize=7, labelpad=1)
    cb.outline.set_linewidth(0.5)
    # (b) patch samples as a density over log depth, with the fitted components
    ax_h = ax_(2.98, 0.42, 1.32, top - 0.46 - 0.42)
    sam = arr["samples"] * to_prior
    fm = np.array(rec["fitted"]["modes"]) * to_prior
    fw, fsg = np.array(rec["fitted"]["weights"]), np.array(rec["fitted"]["sigmas"])
    lo, hi = min(sam.min(), fm.min()) / 1.15, max(sam.max(), fm.max()) * 1.15
    edges = np.linspace(np.log(lo), np.log(hi), 30)
    ax_h.hist(sam, bins=np.exp(edges), weights=np.full(len(sam), 1 / (len(sam) * (edges[1] - edges[0]))),
              color=LIGHT, ec=GREY, lw=0.4)
    xs = np.exp(np.linspace(edges[0], edges[-1], 400))
    peak = []
    for k in (0, 1):
        g = fw[k] * np.exp(-0.5 * (np.log(xs / fm[k]) / fsg[k]) ** 2) / (fsg[k] * np.sqrt(2 * np.pi))
        ax_h.plot(xs, g, color=comp[k][2], lw=1.2)
        peak.append(g.max())
    ax_h.set_ylim(0, 1.3 * max(max(peak), ax_h.get_ylim()[1]))
    tr = ax_h.get_xaxis_transform()
    ax_h.axvline(fm[0], color=comp[0][2], ls=(0, (3, 2)), lw=0.9)
    ax_h.plot([fm[1]] * 2, [0.96, 1], color=comp[1][2], lw=1.2, transform=tr)
    log_ticks(ax_h, 5)
    ax_h.set_xlim(lo, hi)
    # both names above the axes, pushed apart if they collide, kept inside the column
    texts = [(f"{comp[k][1]}:\n" if labels else f"{comp[k][0]}: ") + t
             for k, t in ((0, "read at\nthe keypoint\n(unimodal)"), (1, "second\nmode"))]
    names = [ax_h.annotate(texts[k], (fm[k], 1), xycoords=tr, xytext=(0, 2), textcoords="offset points",
                           ha="center", va="bottom", color=comp[k][2], fontsize=6.5, linespacing=1) for k in (0, 1)]
    pt = 72 / fig.dpi  # points per pixel
    b0, b1 = (n.get_window_extent(fig.canvas.get_renderer()) for n in names)
    push = max(0, (min(b0.x1, b1.x1) - max(b0.x0, b1.x0)) * pt + 4) / 2 * (1 if fm[1] > fm[0] else -1)
    left, right = min(b0.x0 - push / pt, b1.x0 + push / pt), max(b0.x1 - push / pt, b1.x1 + push / pt)
    shift = (min(0, 4.33 * fig.dpi - right) + max(0, 2.62 * fig.dpi - left)) * pt
    names[0].xyann, names[1].xyann = (shift - push, 2), (shift + push, 2)
    sup = rec["reference"]["supports"]
    if isinstance(sup, int) and rec["dump_to_metres"]:  # triangle on the axis, name between axis and tick labels
        refm = np.array(rec["reference"]["depths_m"])
        rx = refm[np.argmin(np.abs(np.log(refm / fm[sup])))]
        ax_h.plot(rx, 0, "^", ms=5, color=DARK, clip_on=False, transform=tr, zorder=5)
        ax_h.annotate("laser scan", (rx, 0), xycoords=tr, xytext=(0, -2), textcoords="offset points", ha="center",
                      va="top", fontsize=6.5)
        ax_h.tick_params(axis="x", direction="in", pad=11)
    ax_h.set_xlabel(f"depth [{unit}]", labelpad=1)
    ax_h.set_ylabel("density over log depth", labelpad=1)
    # (c) second view: source ray, both candidates, the measured match; below it the whole view
    sc, (sx0, sy0) = arr["sec_crop"], arr["sec_crop_origin"]
    wv = 2.05
    hv = wv * sc.shape[0] / sc.shape[1]
    ax_v = bare(ax_(4.38, top - hv, wv, hv), GREY, 1.3)
    ax_v.imshow(sc, extent=(sx0, sx0 + sc.shape[1], sy0 + sc.shape[0], sy0))
    ax_v.plot(*np.atleast_2d(arr["epipolar"]).T, color="white", lw=0.7,
              path_effects=[pe.Stroke(linewidth=1.7, foreground=DARK), pe.Normal()])
    ax_v.set_xlim(sx0, sx0 + sc.shape[1])
    ax_v.set_ylim(sy0 + sc.shape[0], sy0)
    pc, pm = arr["p_cand"], arr["p_match"]
    ax_v.plot(*pc[0], "o", ms=7, mfc="none", mec=comp[0][2], mew=1.6)
    ax_v.plot(*pc[1], "D", ms=6, mfc="none", mec=comp[1][2], mew=1.6)
    ax_v.plot(*pm, "x", color="black", ms=6, mew=1.4)
    taken = [matplotlib.transforms.Bbox.from_bounds(*(ax_v.transData.transform(q) - 6 / pt), 12 / pt, 12 / pt)
             for q in (pc[0], pc[1], pm)]  # the markers
    R_, L_, U_, D_ = (8, 0, "left", "center"), (-8, 0, "right", "center"), (0, 7, "center", "bottom"), \
        (0, -7, "center", "top")
    for k in (0, 1):  # beside the marker, preferably away from the other candidate
        side = [R_, L_] if pc[k][0] >= pc[1 - k][0] else [L_, R_]
        place(ax_v, comp[k][1], pc[k], taken, side + [U_, D_], color=comp[k][2], fontsize=8, bbox=BOX)
    place(ax_v, "match", pm, taken, [D_, U_, R_, L_], fontsize=6.5, bbox=BOX)
    bar = 50 if sc.shape[1] < 600 else 100
    bx, by = sx0 + 0.05 * sc.shape[1], sy0 + 0.93 * sc.shape[0]
    ax_v.plot([bx, bx + bar], [by, by], color="white", lw=2, solid_capstyle="butt")
    ax_v.text(bx + bar / 2, by - 0.025 * sc.shape[0], f"{bar} px", color="white", ha="center", fontsize=6.5)
    note = f"final estimate: {comp[rec['active']][0]}"
    if support_text(rec, comp):
        note += "; " + support_text(rec, comp)
    fig.text(*inch(4.38 + wv / 2, top - hv - 0.06), note, ha="center", va="top", fontsize=7)
    full, ss = arr["sec_small"], float(arr["sec_scale"])
    hf = top - hv - 0.32 - 0.1
    wf = hf * full.shape[1] / full.shape[0]
    ax_f = bare(ax_(4.38 + (wv - wf) / 2, 0.1, wf, hf), GREY, 1.3)
    ax_f.imshow(full)
    ax_f.add_patch(Rectangle((sx0 * ss, sy0 * ss), sc.shape[1] * ss, sc.shape[0] * ss, fill=False, ec="white", lw=0.9))
    ax_f.text(0.02, 0.03, rec["second_view"]["name"], transform=ax_f.transAxes, fontsize=6.5, color="white")
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_pipeline.{e}", dpi=300)
    plt.close(fig)


def fig_factor(rec, out, labels):
    comp = components(rec, labels)
    fig = plt.figure(figsize=(W, H2))
    draw_graph(axes_in(fig, 0.05, 0.5, 2.9, 1.82), rec)
    fig.text(0.1 / W, 2.5 / H2, "(a) factors around one landmark", va="top", fontsize=8, fontweight="bold")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc=LIGHT, mec=DARK, label="variable"),
          plt.Line2D([], [], marker="o", ls="", ms=3.5, color=DARK, label="reprojection factor"),
          plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=GREY, label="depth factor"),
          (plt.Line2D([], [], marker="o", ls="", ms=8.5, mfc="none", mec=MIX, mew=0.9),
           plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=MIX, mew=0.9)),
          plt.Line2D([], [], marker="s", ls="", ms=5, color=GREY, label="per-image scale, fixed in BA")]
    fig.legend(handles=hs, labels=[h.get_label() for h in hs[:3]] + ["max-mixture depth factor",
                                                                      "per-image scale, fixed in BA"],
               loc="lower left", bbox_to_anchor=(0.05 / W, 0.0), ncol=2, frameon=False, handletextpad=0.2,
               columnspacing=1.2, labelspacing=0.3, fontsize=6.5)
    # (b) cost of this observation against the landmark depth in the source camera
    _, u, unit = units(rec)
    m, w, s = (np.array(rec["factor"][k]) for k in ("modes", "weights", "sigmas"))
    fx = rec["final_depth"] * u
    lo, hi = min(m.min() * u, fx) / 1.4, max(m.max() * u, fx) * 1.4
    x = np.exp(np.linspace(np.log(lo), np.log(hi), 4000))
    mix, k = mixture_cost(x / u, m, s, w)
    uni = 0.5 * (np.log(x / u / rec["read"]) / rec["read_sigma"]) ** 2
    breaks = np.flatnonzero(np.diff(k)) + 1
    jumps = [max(mix[b - 1], mix[b]) for b in breaks]
    top = 1.25 * max(jumps) if jumps else COST_CLIP  # just above the switch
    ax = axes_in(fig, 3.75, 0.5, 2.65, 1.35)
    for seg in np.split(np.arange(len(x)), breaks):
        ax.plot(x[seg], mix[seg], color=comp[k[seg[0]]][2], lw=1.6, solid_capstyle="butt")
    ax.plot(x, uni, color=DARK, ls=(0, (3, 2)), lw=0.9, zorder=4)
    for b in breaks:
        ax.plot([x[b]] * 2, [mix[b - 1], mix[b]], color=MIX, lw=0.9, zorder=5)
        ax.plot([x[b]] * 2, [0, 0.05 * top], color=MIX, lw=0.9, zorder=5)
    if len(breaks):  # one label, at the lowest switch, on its side away from the final estimate
        b = breaks[int(np.argmin(jumps))]
        right = x[b] > fx
        ax.annotate("component switch", (x[b], jumps[int(np.argmin(jumps))]), xytext=(4 if right else -4, 3),
                    textcoords="offset points", ha="left" if right else "right", va="bottom", color=MIX, fontsize=6.5)
    tr = ax.get_xaxis_transform()
    for kk in (0, 1):  # names under their minima, between the axis and the tick labels
        ax.annotate(comp[kk][1], (m[kk] * u, 0), xycoords=tr, xytext=(0, -2), textcoords="offset points",
                    ha="center", va="top", color=comp[kk][2], fontsize=7.5)
    sym, _, col = comp[rec["active"]]
    ax.axvline(fx, color=col, lw=0.8)
    u_fx = 0.5 * (np.log(rec["final_depth"] / rec["read"]) / rec["read_sigma"]) ** 2
    up = 2
    if u_fx > top:  # the unimodal curve leaves the plot: say where it is
        ax.plot(fx, 1, "^", ms=3.5, color=DARK, transform=tr, clip_on=False, zorder=6)
        ax.annotate(f"unimodal cost here: {u_fx:.0f}", (fx, 1), xycoords=tr, xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5)
        up = 13
    ax.annotate(f"final estimate: {sym} active", (fx, 1), xycoords=tr, xytext=(0, up), textcoords="offset points",
                ha="center", va="bottom", color=col, fontsize=7)
    log_ticks(ax, 6)
    ax.tick_params(axis="x", direction="in", pad=11)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, top)
    ax.set_xlabel(f"landmark depth in the source camera [{unit}]", labelpad=1)
    ax.set_ylabel("cost", labelpad=1)
    fig.legend([plt.Line2D([], [], color=DARK, ls=(0, (3, 2)), lw=0.9),
                (plt.Line2D([], [], color=NEAR, lw=1.6), plt.Line2D([], [], color=FAR, lw=1.6))],
               ["unimodal", "max-mixture (colour: active component)"], handler_map={tuple: HandlerTuple(None, pad=0)},
               loc="lower left", bbox_to_anchor=(3.45 / W, 2.18 / H2), ncol=2, frameon=False, handlelength=2.2,
               handletextpad=0.4, columnspacing=1.2, fontsize=6.5, borderaxespad=0)
    fig.text(3.35 / W, 2.5 / H2, "(b) cost of this depth observation", va="top", fontsize=8, fontweight="bold")
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_factor.{e}", dpi=300)
    plt.close(fig)


def captions(rec, out, labels):
    comp = components(rec, labels)
    name = {k: comp[k][0] + (f" ({labels[k]})" if labels else "") for k in (0, 1)}
    sup = support_text(rec, comp)
    colour = {k: "rust" if comp[k][2] == NEAR else "blue" for k in (0, 1)}
    i, j = rec["source"]["imid"], rec["second_view"]["imid"]
    act = comp[rec["active"]][0]
    u = rec["dump_to_metres"]
    unit = ("Depths are predicted depth times the per-image scale, in metres of the laser scan." if u else
            "Depths are predicted depth times the per-image scale, in bundle-adjustment units (no laser scan).")
    fin = f" at {rec['final_depth'] * u:.2f}\\,m" if u else ""
    tt = lambda s: s.replace("_", r"\_")  # noqa: E731
    fit = rec["fitted"]
    tex = rf"""% scripts/fig_method.py, run {rec['run']}, commit {rec['commit']}
\caption{{Method overview on ETH3D \emph{{{rec['scene']}}}. Top: (i) input photographs, (ii) matches and the predicted
depth, (iii) bundle adjustment with depth factors, (iv) the sparse reconstruction from above with the source camera
$C_{{{i}}}$ (\texttt{{{tt(rec['source']['name'])}}}, dark) and the second view $C_{{{j}}}$
(\texttt{{{tt(rec['second_view']['name'])}}}, grey outline); the purple ring marks landmark $\ell_j$.
Bottom: (a) the keypoint and the depth patch the mixture fit reads, at its sampling resolution (veiled cells lie
outside the fitting disk, hatched cells are invalid); (b) the patch samples and the two fitted components: {name[0]},
the read at the keypoint that the unimodal factor uses (dashed; weight {fit['weights'][0]:.2f}, log-sigma
{fit['sigmas'][0]:.3f}), and the second mode {name[1]}, weight {fit['weights'][1]:.2f}, log-sigma
{fit['sigmas'][1]:.3f}{'; the ' + sup + ' (triangle)' if sup else ''}; (c) both hypotheses back-projected along the
source ray (white line) and projected into the second view (circle {comp[0][0]}, diamond {comp[1][0]}),
{rec['separation_px']:.0f}\,px apart, against the measured match (cross). Rust marks the nearer hypothesis, blue the
farther. {unit} The max-mixture factor ends on {act}.}}

\caption{{(a) Factors around landmark $\ell_j$ in the last global bundle adjustment: reprojection factors (filled
dots), depth factors (open dots), the example's max-mixture depth factor $\phi^d_{{{i}j}}$ (purple double ring) and
its per-image log-scale $s_{{{i}}}$, held fixed during bundle adjustment and re-estimated between rounds. (b) Cost of
this one observation against the landmark depth in $C_{{{i}}}$: unimodal factor (dashed) and max-mixture factor,
coloured by the active component ({comp[0][0]} {colour[0]}, {comp[1][0]} {colour[1]}). At a component switch the cost
jumps by the difference of the normalisers $\log(\sigma_k/w_k)$, which only select the component. {unit} The final
estimate{fin} uses {act}.}}
"""
    (out / "captions.tex").write_text(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", nargs=2, help="surface names of d_1 (the read) and d_2 (the second mode)")
    args = ap.parse_args()
    rec = json.loads((args.bundle / "record.json").read_text())
    arr = np.load(args.bundle / "arrays.npz")
    scene = np.load(args.scene / "scene.npz")
    info = json.loads((args.scene / "scene.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    fig_pipeline(rec, arr, scene, info, args.out, args.labels)
    fig_factor(rec, args.out, args.labels)
    captions(rec, args.out, args.labels)
    shutil.copy(args.bundle / "record.json", args.out / "record.json")


if __name__ == "__main__":
    main()
