"""Method figures from a bundle written by fig_method_data.py: fig_pipeline (overview strip and zoom on one feature)
and fig_factor (factor-graph neighbourhood and the cost of one depth observation). Pure numpy/matplotlib/PIL.

Usage: python scripts/fig_method.py --bundle <out>/<imid>_<p2d> --scene <out> --out <dir> [--labels <d_1> <d_2>]

d_1 is the read at the keypoint (the unimodal depth), d_2 the second mode; rust marks the nearer of the two, blue the
farther. Depths are metres of the laser scan (predicted depth times the per-image scale, times the BA-to-metres
factor) when the record has a reference, else BA units. With record["compare"] (fig_method_data.py --compare) the
other run's landmark is drawn next to the max-mixture run's.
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
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox

NEAR, FAR, MIX, DARK, GREY = "#B5541F", "#22628A", "#7B4B7F", "#1F2A33", "#6B7780"
LIGHT, CAM, POINTS, MATCH = "#E8ECEF", "#A7B0B6", "#9AA3A9", "#F2C14E"
TITLE, LABEL, ANNOT = 8, 7, 6.5  # pt: panel titles, axis labels, annotations and ticks
LW_CURVE, LW_REF, LW_HL = 1.4, 0.8, 1.2  # curves, reference lines, highlighted frames
COST_CLIP = 12.5  # 0.5 * 5^2, when no switch is in range
W, H1, H2 = 6.5, 5.0, 2.6
BOX = dict(fc="white", ec="none", pad=0.6, alpha=0.85)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": LABEL, "axes.titlesize": LABEL, "axes.labelsize": LABEL, "xtick.labelsize": ANNOT,
    "ytick.labelsize": ANNOT, "legend.fontsize": ANNOT, "axes.linewidth": 0.6, "axes.edgecolor": DARK,
    "text.color": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "pdf.fonttype": 42, "savefig.facecolor": "white",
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


def laser_depth(rec):
    """Laser depth nearest the mode it supports, in metres; None without single-mode support."""
    sup, u = rec["reference"]["supports"], rec["dump_to_metres"]
    if not isinstance(sup, int) or not u:
        return None
    refm = np.array(rec["reference"]["depths_m"])
    return float(refm[np.argmin(np.abs(np.log(refm / (rec["factor"]["modes"][sup] * u))))])


def compare_depth(rec):
    """The compare run's landmark depth in the plotted unit, None without one."""
    c = rec.get("compare")
    return c["depth_m"] if c and c["has_point"] and c.get("depth_m") and rec["dump_to_metres"] else None


def support_text(rec, comp):
    sup = rec["reference"]["supports"]
    if isinstance(sup, int):
        return f"laser scan supports {comp[sup][0]}"
    return "" if sup == "no reference" else "laser scan does not single out one mode"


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


def marker_box(ax, xy, half=6):
    """Pixel box of half-size `half` points around a data point, to keep labels off markers."""
    c, h = ax.transData.transform(xy), half * ax.figure.dpi / 72
    return Bbox.from_extents(c[0] - h, c[1] - h, c[0] + h, c[1] + h)


def curve_boxes(ax, x, y):
    """Small pixel boxes along a curve (or a vertical line), to keep labels off it."""
    pts = ax.transData.transform(np.c_[x, y])
    return [Bbox.from_extents(px - 1.5, py - 1.5, px + 1.5, py + 1.5) for px, py in pts]


def place(ax, text, xy, taken, offsets, lead=True, **kw):
    """Annotation at the first offset (dx, dy, ha, va) whose box stays inside the axes and clear of the boxes taken;
    offsets farther than 8 pt get a thin leader line."""
    r = ax.figure.canvas.get_renderer()
    box = ax.get_window_extent(r)
    for n, (dx, dy, ha, va) in enumerate(offsets + offsets[:1]):
        lead_kw = dict(arrowprops=dict(arrowstyle="-", lw=0.5, color=kw.get("color", DARK), shrinkA=0, shrinkB=4)) \
            if lead and np.hypot(dx, dy) > 8 else {}
        a = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **lead_kw, **kw)
        a.update_positions(r)
        b = Text.get_window_extent(a, r).padded(2)  # the text alone, not its leader
        inside = b.x0 >= box.x0 + 2 and b.x1 <= box.x1 - 2 and b.y0 >= box.y0 + 2 and b.y1 <= box.y1 - 2
        if n == len(offsets) or (inside and not any(b.overlaps(t) for t in taken)):
            taken.append(b)
            return a
        a.remove()


R_, L_, U_, D_ = (7, 0, "left", "center"), (-7, 0, "right", "center"), (0, 6, "center", "bottom"), \
    (0, -6, "center", "top")
_DIRS = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
         (0.7, 0.7, "left", "bottom"), (-0.7, 0.7, "right", "bottom"), (0.7, -0.7, "left", "top"),
         (-0.7, -0.7, "right", "top")]
AROUND = [(r * x, r * y, ha, va) for r in (7, 16, 26) for x, y, ha, va in _DIRS]  # rings of growing radius
VERTICAL = [(0, r * y, "center", va) for r in (7, 16, 26) for y, va in ((1, "bottom"), (-1, "top"))]


def separate(fig, anns, left_in, right_in):
    """Push annotations (ordered left to right, at most two) apart and keep them within [left_in, right_in] inches."""
    r, pt = fig.canvas.get_renderer(), 72 / fig.dpi
    b = [a.get_window_extent(r) for a in anns]
    push = max(0, (b[0].x1 - b[-1].x0) * pt + 4) / 2 if len(b) == 2 else 0
    moves = [-push, push][: len(b)] if len(b) == 2 else [0]
    lo = min(bb.x0 + m / pt for bb, m in zip(b, moves))
    hi = max(bb.x1 + m / pt for bb, m in zip(b, moves))
    shift = (min(0, right_in * fig.dpi - hi) + max(0, left_in * fig.dpi - lo)) * pt
    for a, m in zip(anns, moves):
        a.xyann = (a.xyann[0] + shift + m, a.xyann[1])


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
                ax.text(p[0] - 0.035, p[1] + 0.06, r"$\phi^d_{%d\,j}$" % fi["imid"], color=MIX, ha="right",
                        fontsize=LABEL)
                # the per-image scale is a fixed parameter of the depth factor, not a variable
                sq = np.array([0.12, p[1]])
                ax.plot([sq[0], p[0]], [sq[1], p[1]], color=GREY, lw=0.6, ls=":", zorder=1)
                ax.plot(*sq, "s", ms=5, color=GREY, zorder=3)
                ax.text(sq[0], sq[1] + 0.06, r"$s_{%d}$" % fi["imid"], color=GREY, ha="center", fontsize=LABEL)
                ax.text(sq[0], sq[1] - 0.06, "re-estimated\nbetween rounds", color=GREY, ha="center", va="top",
                        fontsize=ANNOT, linespacing=1.1)
        ax.plot(*cam, "o", ms=ms, mfc=LIGHT, mec=DARK, mew=0.8, zorder=4)
        if labels:
            ax.text(*cam, r"$C_{%d}$" % fi["imid"], ha="center", va="center", fontsize=LABEL, zorder=5)
    ax.plot(*lm, "o", ms=ms, mfc=LIGHT, mec=DARK, mew=0.8, zorder=4)
    if labels:
        ax.text(*lm, r"$\ell_j$", ha="center", va="center", fontsize=LABEL, zorder=5)


def top_down(ax, scene, info):
    """Top-down orthographic view (drops the axis along which the camera centres vary least): points, frustums,
    the two highlighted cameras labelled."""
    R, C = scene["R"], -np.einsum("nji,nj->ni", scene["R"], scene["t"])
    centre = C.mean(0)
    A = np.linalg.svd(C - centre, full_matrices=False)[2][:2]  # the two axes of largest camera spread
    p, c2 = (scene["xyz"] - centre) @ A.T, (C - centre) @ A.T
    lo, hi = np.percentile(p, [2, 98], axis=0)
    p = p[np.all((p >= lo) & (p <= hi), axis=1)]
    p = p[np.random.default_rng(0).permutation(len(p))[:3000]]  # thinned so the frustums read
    ax.scatter(*p.T, s=0.08, color=POINTS, alpha=0.6, linewidths=0, rasterized=True)
    L = 0.06 * np.ptp(np.vstack([p, c2]), axis=0).max()
    order = sorted(range(len(C)), key=lambda n: int(scene["ids"][n]) in (info["source"], info["second"]))
    tips = {}
    for n in order:  # source and second view drawn last
        i, f, r = int(scene["ids"][n]), A @ R[n][2], A @ R[n][0]
        tri = np.array([c2[n], c2[n] + L * (f + 0.55 * r), c2[n] + L * (f - 0.55 * r)])
        style = ({"fc": DARK, "ec": DARK, "lw": 0.8} if i == info["source"] else
                 {"fill": False, "ec": GREY, "lw": LW_HL} if i == info["second"] else
                 {"fill": False, "ec": CAM, "lw": 0.6})
        ax.add_patch(Polygon(tri, closed=True, zorder=3, **style))
        tips[i] = tri.mean(0)
    lm = (scene["landmark"] - centre) @ A.T
    ax.plot(*lm, "o", ms=7, mfc="none", mec=MIX, mew=LW_HL, zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.apply_aspect()
    taken = [marker_box(ax, lm, 5), marker_box(ax, tips[info["source"]], 4), marker_box(ax, tips[info["second"]], 4)]
    for i, col in ((info["source"], DARK), (info["second"], GREY)):
        place(ax, f"$C_{{{i}}}$", tips[i], taken, AROUND, color=col, fontsize=ANNOT, bbox=BOX, zorder=5)
    return lm


def fig_pipeline(rec, arr, scene, info, out, labels):
    comp = components(rec, labels)
    to_prior, u, unit = units(rec)
    fig = plt.figure(figsize=(W, H1))
    ax_ = lambda *b: axes_in(fig, *b)  # noqa: E731
    inch = lambda x, y: (x / W, y / H1)  # noqa: E731
    # overview strip
    steps = ["(i) photographs", "(ii) matches and\npredicted depth", "(iii) bundle adjustment\nwith depth factors",
             "(iv) sparse\nreconstruction"]
    for x, s in zip([0.75, 2.42, 3.9, 5.55], steps):
        fig.text(*inch(x, 4.95), s, ha="center", va="top", fontsize=TITLE, fontweight="bold")
    for x in (1.5, 3.2, 4.47):
        fig.add_artist(FancyArrowPatch(inch(x, 4.05), inch(x + 0.15, 4.05), arrowstyle="-|>", mutation_scale=7,
                                       color=GREY, lw=LW_REF, transform=fig.transFigure))
    for n, (k, col) in enumerate([("thumb_4", None), ("thumb_3", None), ("thumb_second", GREY),
                                  ("thumb_source", DARK)]):
        h = 0.95 * scene[k].shape[0] / scene[k].shape[1]
        bare(ax_(0.08 + 0.13 * n, 4.55 - 0.11 * n - h, 0.95, h), col or "white", LW_HL if col else 0.8).imshow(
            scene[k])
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
        ax.add_patch(Rectangle((x0, 0), img.shape[1] - 1, img.shape[0] - 1, fill=False, ec=col, lw=LW_HL))
    pd = scene["pred_depth"]
    hd = 0.62 * pd.shape[0] / pd.shape[1]
    bare(ax_(1.7, 4.5 - h - hd, 0.62, hd), DARK, LW_HL).imshow(pd, cmap="viridis")
    fig.text(*inch(2.4, 4.5 - h - hd / 2), "predicted depth\nof the source", va="center", fontsize=ANNOT,
             color=GREY)
    draw_graph(ax_(3.38, 3.45, 1.04, 1.15), rec, labels=False)
    ax4 = ax_(4.65, 3.4, 1.8, 1.38)
    lm = top_down(ax4, scene, info)
    # connector strip from the landmark to the zoom
    lx = fig.transFigure.inverted().transform(ax4.transData.transform(lm))[0]
    fig.add_artist(Rectangle(inch(0.03, 3.33), 6.44 / W, 0.03 / H1, transform=fig.transFigure, color=MIX, alpha=0.35,
                             lw=0))
    fig.add_artist(ConnectionPatch(lm, (lx, 3.36 / H1), "data", "figure fraction", axesA=ax4, color=MIX, lw=0.6,
                                   alpha=0.7, shrinkA=3.5))
    fig.add_artist(Rectangle(inch(0.03, 0.02), 6.44 / W, 3.31 / H1, transform=fig.transFigure, fill=False, ec=LIGHT,
                             lw=1.0))
    for x, t in zip([0.1, 2.66, 4.36], ["(a) Where is the feature?", "(b) What does the second\nhypothesis add?",
                                        "(c) Which hypothesis do the\nother views support?"]):
        fig.text(*inch(x, 3.25), t, va="top", fontsize=TITLE, fontweight="bold")
    top, row_a, row_b = 2.88, 1.33, (0.12, 0.95)  # common grid of the zoom: panel tops, row A bottom, row B
    kp = arr["kp"]
    # (a) source image (row A); RGB crop and depth patch at the sampling resolution of the fit (row B)
    small, cs = arr["src_small"], float(arr["src_scale"])
    hs = top - row_a
    ax_s = bare(ax_(0.1, row_a, hs * small.shape[1] / small.shape[0], hs), DARK, LW_HL)
    ax_s.imshow(small)
    ax_s.text(0.03, 0.04, rec["source"]["name"], transform=ax_s.transAxes, fontsize=ANNOT, color="white")
    crop, (ox, oy) = arr["src_crop"], arr["src_crop_origin"]
    ax_s.add_patch(Rectangle((ox * cs, oy * cs), crop.shape[1] * cs, crop.shape[0] * cs, fill=False, ec="white",
                             lw=0.9))
    hb = row_b[1] - row_b[0]
    ax_c = bare(ax_(0.1, row_b[0], hb, hb))
    ax_c.imshow(crop, extent=(ox, ox + crop.shape[1], oy + crop.shape[0], oy))
    ax_c.plot(*kp, "+", color="white", ms=7, mew=1.0)
    ax_c.set_title("image", pad=2)
    for xa in (ox, ox + crop.shape[1]):
        fig.add_artist(ConnectionPatch((xa * cs, (oy + crop.shape[0]) * cs), (xa, oy), "data", "data", axesA=ax_s,
                                       axesB=ax_c, color=GREY, lw=0.5))
    valid, disk = arr["patch_valid"], arr["patch_disk"]
    (r0, c0), (cw, ch) = arr["patch_origin_cell"], arr["patch_cell_px"]
    ext = (c0 * cw, (c0 + valid.shape[1]) * cw, (r0 + valid.shape[0]) * ch, r0 * ch)
    ax_d = bare(ax_(0.1 + hb + 0.12, row_b[0], hb, hb))
    im = ax_d.imshow(np.where(valid, arr["patch"] * to_prior, np.nan), extent=ext, interpolation="nearest",
                     cmap="viridis")
    for i, j in zip(*np.nonzero(~valid | ~disk)):  # hatched: invalid; veiled: valid but outside the fit's disk
        cell = (ext[0] + j * cw, ext[3] + i * ch)
        ax_d.add_patch(Rectangle(cell, cw, ch, fc="white", ec=GREY, lw=0, hatch="////") if not valid[i, j] else
                       Rectangle(cell, cw, ch, fc="white", alpha=0.55, lw=0))
    ax_d.plot(*kp, "+", color="white", ms=7, mew=1.0)
    ax_d.set_title(f"depth ({cw:.0f} px cells)", pad=2)
    cb = fig.colorbar(im, cax=ax_(0.1 + 2 * hb + 0.17, row_b[0], 0.06, hb))
    cb.ax.yaxis.set_major_locator(MaxNLocator(3))
    cb.ax.tick_params(width=0.5, length=2)
    cb.set_label(f"[{unit}]", labelpad=1)
    cb.outline.set_linewidth(0.5)
    # (b) depth hypotheses above, patch samples below, one depth axis
    sam = arr["samples"] * to_prior
    fm = np.array(rec["factor"]["modes"]) * u  # = fitted modes x prior_to_metres
    fs = np.array(rec["factor"]["sigmas"])
    lo = min(sam.min(), (fm * np.exp(-fs)).min()) / 1.12
    hi = max(sam.max(), (fm * np.exp(fs)).max()) * 1.12
    ax_k = ax_(3.32, 2.2, 0.98, 0.45)  # hypotheses
    ax_p = ax_(3.32, 1.7, 0.98, 0.45)  # samples
    edges = np.exp(np.linspace(np.log(lo), np.log(hi), 30))
    ax_p.hist(sam, bins=edges, color=LIGHT, ec=GREY, lw=0.4)
    ax_p.yaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax_p.set_xlabel(f"depth [{unit}]", labelpad=1)
    for a in (ax_k, ax_p):
        log_ticks(a, 5)
        a.set_xlim(lo, hi)
    ax_k.set_ylim(0, 1)
    ax_k.set_yticks([])
    ax_k.spines["left"].set_visible(False)
    ax_k.tick_params(axis="x", labelbottom=False)
    fig.text(*inch(3.27, 2.2 + 0.225), "hypotheses", ha="right", va="center", fontsize=ANNOT, color=GREY)
    fig.text(*inch(3.1, 1.7 + 0.225), "samples", ha="right", va="center", fontsize=ANNOT, color=GREY)
    taken = []
    for k in (0, 1):  # line at the depth with a +-1 sigma bar; the band below the lines is the laser label's
        ax_k.plot([fm[k]] * 2, [0.45, 1], color=comp[k][2], lw=LW_CURVE, solid_capstyle="butt")
        ax_k.errorbar(fm[k], 0.72, xerr=[[fm[k] * (1 - np.exp(-fs[k]))], [fm[k] * (np.exp(fs[k]) - 1)]],
                      color=comp[k][2], lw=LW_REF, capsize=2, capthick=LW_REF)
    texts = [f"{comp[0][1]}:\nread at the\nkeypoint", f"{comp[1][1]}:\nsecond\nmode"]
    names = [ax_k.annotate(texts[k], (fm[k], 1), xycoords=ax_k.get_xaxis_transform(), xytext=(0, 3),
                           textcoords="offset points", ha="center", va="bottom", color=comp[k][2], fontsize=ANNOT,
                           linespacing=1) for k in (0, 1)]
    separate(fig, [names[k] for k in np.argsort(fm)], 2.66, 4.33)
    rx = laser_depth(rec)
    if rx is not None:  # triangle on the hypotheses' baseline, label beside it away from the other hypothesis
        sup = rec["reference"]["supports"]
        ax_k.plot(rx, 0, "^", ms=5, color=DARK, clip_on=False, zorder=5)
        side = [R_, L_] if rx >= fm[1 - sup] else [L_, R_]
        place(ax_k, "laser scan", (rx, 0.25), taken, [(s[0], s[1], s[2], "center") for s in side], fontsize=ANNOT)
    fig.text(*inch(2.66, 1.2), "width: sample spread and predicted\ndepth uncertainty; equal weights", va="top",
             fontsize=ANNOT, color=GREY, linespacing=1.1)
    # (c) second view: source ray, both candidates, the measured match (and the two runs' landmarks); the whole view
    sc, (sx0, sy0) = arr["sec_crop"], arr["sec_crop_origin"]
    hv = top - row_a
    wv = hv * sc.shape[1] / sc.shape[0]
    ax_v = bare(ax_(4.36, row_a, wv, hv), GREY, LW_HL)
    ax_v.imshow(sc, extent=(sx0, sx0 + sc.shape[1], sy0 + sc.shape[0], sy0))
    ax_v.plot(*np.atleast_2d(arr["epipolar"]).T, color="white", lw=0.7,
              path_effects=[pe.Stroke(linewidth=1.7, foreground=DARK), pe.Normal()])
    ax_v.set_xlim(sx0, sx0 + sc.shape[1])
    ax_v.set_ylim(sy0 + sc.shape[0], sy0)
    pc, pm = arr["p_cand"], arr["p_match"]
    cmp_d = compare_depth(rec)
    shown = [(pc[0], comp[0][1], dict(marker="o", ms=7, mfc="none", mec=comp[0][2], mew=1.6), comp[0][2]),
             (pc[1], comp[1][1], dict(marker="D", ms=6, mfc="none", mec=comp[1][2], mew=1.6), comp[1][2]),
             (pm, "match", dict(marker="x", ms=6, color="black", mew=1.4), DARK)]
    if cmp_d is not None:
        pcmp = arr["p_compare"]
        if np.isfinite(pcmp).all():
            shown.append((pcmp, "unimodal run", dict(marker="s", ms=6, mfc="none", mec=DARK, mew=1.2), DARK))
        shown.append((arr["p_final"], "max-mixture run", dict(marker="o", ms=3.5, color=MIX, mew=0), MIX))
    for q, _, style, _ in shown:
        ax_v.plot(*q, ls="", **style)
    taken = [marker_box(ax_v, q) for q, *_ in shown]
    for n, (q, text, _, col) in enumerate(shown):  # beside the marker, candidates preferably away from each other
        first = ([R_, L_] if pc[n][0] >= pc[1 - n][0] else [L_, R_]) if n < 2 else VERTICAL
        place(ax_v, text, q, taken, first + AROUND, color=col, fontsize=ANNOT, bbox=BOX)
    bar = 50 if sc.shape[1] < 600 else 100
    bx, by = sx0 + 0.05 * sc.shape[1], sy0 + 0.93 * sc.shape[0]
    ax_v.plot([bx, bx + bar], [by, by], color="white", lw=2, solid_capstyle="butt")
    ax_v.text(bx + bar / 2, by - 0.025 * sc.shape[0], f"{bar} px", color="white", ha="center", fontsize=ANNOT)
    ax_v.text(0.03, 0.96, rec["second_view"]["name"], transform=ax_v.transAxes, fontsize=ANNOT, color="white",
              va="top")
    if cmp_d is not None:
        note = f"landmark: max-mixture run {rec['final_depth'] * u:.2f} m,\nunimodal run {cmp_d:.2f} m"
        note += "" if rx is None else f", laser scan {rx:.2f} m"
    else:
        note = f"final estimate: {comp[rec['active']][0]}"
        note += f"; {support_text(rec, comp)}" if support_text(rec, comp) else ""
    fig.text(*inch(4.36 + wv / 2, row_a - 0.05), note, ha="center", va="top", fontsize=ANNOT, linespacing=1.1)
    full, ss = arr["sec_small"], float(arr["sec_scale"])
    wf = hb * full.shape[1] / full.shape[0]
    ax_f = bare(ax_(4.36 + (wv - wf) / 2, row_b[0], wf, hb), GREY, LW_HL)
    ax_f.imshow(full)
    ax_f.add_patch(Rectangle((sx0 * ss, sy0 * ss), sc.shape[1] * ss, sc.shape[0] * ss, fill=False, ec="white", lw=0.9))
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_pipeline.{e}", dpi=300)
    plt.close(fig)


def fig_factor(rec, out, labels):
    comp = components(rec, labels)
    fig = plt.figure(figsize=(W, H2))
    draw_graph(axes_in(fig, 0.05, 0.5, 2.9, 1.82), rec)
    fig.text(0.1 / W, 2.5 / H2, "(a) factors around one landmark", va="top", fontsize=TITLE, fontweight="bold")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc=LIGHT, mec=DARK),
          plt.Line2D([], [], marker="o", ls="", ms=3.5, color=DARK),
          plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=GREY),
          (plt.Line2D([], [], marker="o", ls="", ms=8.5, mfc="none", mec=MIX, mew=0.9),
           plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=MIX, mew=0.9)),
          plt.Line2D([], [], marker="s", ls="", ms=5, color=GREY)]
    fig.legend(hs, ["variable", "reprojection factor", "depth factor", "max-mixture depth factor",
                    "per-image scale, fixed in BA"], loc="lower left", bbox_to_anchor=(0.05 / W, 0.0), ncol=2,
               frameon=False, handletextpad=0.2, columnspacing=1.2, labelspacing=0.3)
    # (b) cost of this observation against the landmark depth in the source camera
    _, u, unit = units(rec)
    m, w, s = (np.array(rec["factor"][k]) for k in ("modes", "weights", "sigmas"))
    fx, cx, rx = rec["final_depth"] * u, compare_depth(rec), laser_depth(rec)
    span = [d for d in [*(m * u), fx, cx, rx] if d is not None]
    lo, hi = min(span) / 1.3, max(span) * 1.3
    x = np.exp(np.linspace(np.log(lo), np.log(hi), 4000))
    mix, k = mixture_cost(x / u, m, s, w)
    uni = 0.5 * (np.log(x / u / rec["read"]) / rec["read_sigma"]) ** 2
    breaks = np.flatnonzero(np.diff(k)) + 1
    jumps = [max(mix[b - 1], mix[b]) for b in breaks]
    top = 1.25 * max(jumps) if jumps else COST_CLIP  # just above the switch
    ax = axes_in(fig, 3.75, 0.5, 2.65, 1.25)
    for seg in np.split(np.arange(len(x)), breaks):
        ax.plot(x[seg], mix[seg], color=comp[k[seg[0]]][2], lw=LW_CURVE, solid_capstyle="butt")
    ax.plot(x, uni, color=DARK, ls=(0, (3, 2)), lw=LW_REF, zorder=4)
    for b in breaks:
        ax.plot([x[b]] * 2, [mix[b - 1], mix[b]], color=MIX, lw=LW_REF, zorder=5)
        ax.plot([x[b]] * 2, [0, 0.05 * top], color=MIX, lw=LW_REF, zorder=5)
    log_ticks(ax, 6)
    ax.tick_params(axis="x", direction="in", pad=11)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, top)
    tr = ax.get_xaxis_transform()
    yv = np.linspace(0, top, 50)
    taken = sum((curve_boxes(ax, x[::20], np.minimum(c[::20], top)) for c in (mix, uni)), [])
    taken += sum((curve_boxes(ax, np.full(50, v), yv) for v in (fx, cx) if v is not None), [])
    if len(breaks):  # one label, at the lowest switch: beside its top, else just above its axis tick
        b = breaks[int(np.argmin(jumps))]
        h = min(jumps) / top * ax.get_window_extent().height * 72 / fig.dpi  # points above the axis
        side = [(4, 3, "left", "bottom"), (-4, 3, "right", "bottom")][:: 1 if x[b] > fx else -1]
        place(ax, "component\nswitch", (x[b], min(jumps)), taken, side + [(0, 7 - h, "center", "bottom")],
              lead=False, color=MIX, fontsize=ANNOT, linespacing=1)
    for kk in (0, 1):  # names under their minima, between the axis and the tick labels
        ax.annotate(comp[kk][1], (m[kk] * u, 0), xycoords=tr, xytext=(0, -2), textcoords="offset points",
                    ha="center", va="top", color=comp[kk][2], fontsize=ANNOT)
    if rx is not None:
        ax.plot(rx, 0.03, "^", ms=5, color=DARK, transform=tr, clip_on=False, zorder=6)
    sym, _, col = comp[rec["active"]]
    ax.axvline(fx, color=col, lw=LW_REF)
    up, tops = 2, []
    if cx is not None:
        ax.axvline(cx, color=DARK, lw=LW_REF, ls=(0, (3, 2)))
        tops.append((cx, ax.annotate("unimodal run", (cx, 1), xycoords=tr, xytext=(0, 2), textcoords="offset points",
                                     ha="center", va="bottom", fontsize=ANNOT)))
    else:
        u_fx = 0.5 * (np.log(rec["final_depth"] / rec["read"]) / rec["read_sigma"]) ** 2
        if u_fx > top:  # the unimodal curve leaves the plot: say where it is
            ax.plot(fx, 1, "^", ms=3.5, color=DARK, transform=tr, clip_on=False, zorder=6)
            ax.annotate(f"unimodal cost here: {u_fx:.0f}", (fx, 1), xycoords=tr, xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=ANNOT)
            up = 12
    final = f"max-mixture run, {sym} active" if cx is not None else f"final estimate: {sym} active"
    tops.append((fx, ax.annotate(final, (fx, 1), xycoords=tr, xytext=(0, up), textcoords="offset points",
                                 ha="center", va="bottom", color=col, fontsize=ANNOT)))
    separate(fig, [a for _, a in sorted(tops, key=lambda t: t[0])], 3.45, 6.45)
    ax.set_xlabel(f"landmark depth in the source camera [{unit}]", labelpad=1)
    ax.set_ylabel("cost", labelpad=1)
    handles = [plt.Line2D([], [], color=DARK, ls=(0, (3, 2)), lw=LW_REF)]
    names = ["unimodal"]
    if rx is not None:
        handles.append(plt.Line2D([], [], marker="^", ls="", ms=5, color=DARK))
        names.append("laser scan")
    handles.append((plt.Line2D([], [], color=NEAR, lw=LW_CURVE), plt.Line2D([], [], color=FAR, lw=LW_CURVE)))
    names.append("max-mixture (colour: active component)")
    fig.legend(handles, names, handler_map={tuple: HandlerTuple(None, pad=0)}, loc="lower left",
               bbox_to_anchor=(3.45 / W, 2.05 / H2), ncol=2, frameon=False, handlelength=2.0, handletextpad=0.4,
               columnspacing=1.0, borderaxespad=0, labelspacing=0.2)
    fig.text(3.35 / W, 2.5 / H2, "(b) cost of this depth observation", va="top", fontsize=TITLE, fontweight="bold")
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_factor.{e}", dpi=300)
    plt.close(fig)


def captions(rec, out, labels):
    comp = components(rec, labels)
    name = {k: comp[k][0] + (f" ({labels[k]})" if labels else "") for k in (0, 1)}
    i, j = rec["source"]["imid"], rec["second_view"]["imid"]
    act, u = comp[rec["active"]][0], rec["dump_to_metres"]
    unit = ("Depths are predicted depth times the per-image scale, in metres of the laser scan." if u else
            "Depths are predicted depth times the per-image scale, in bundle-adjustment units (no laser scan).")
    sup, rx, cx = support_text(rec, comp), laser_depth(rec), compare_depth(rec)
    runs = (f" Landmark depth: max-mixture run {rec['final_depth'] * u:.2f}\\,m, unimodal run {cx:.2f}\\,m"
            + ("" if rx is None else f", laser scan {rx:.2f}\\,m") + "." if cx is not None else
            f" The max-mixture run ends on {act}{'; the ' + sup if sup else ''}.")
    tex = rf"""% scripts/fig_method.py, run {rec['run']}, commit {rec['commit']}
\caption{{Method overview on ETH3D \emph{{{rec['scene']}}}: photographs, matches and predicted depth, bundle adjustment
with depth factors, and the reconstruction from above (source $C_{{{i}}}$ dark, second view $C_{{{j}}}$ grey,
landmark $\ell_j$ purple). (a) The keypoint and its depth patch; (b) the two depth hypotheses, {name[0]} read at the
keypoint and the second mode {name[1]}, with $\pm1\sigma$ bars, over the patch samples; (c) two-view geometry: both
hypotheses projected along the source ray into $C_{{{j}}}$ against the measured match. Bundle adjustment selects the
hypothesis nearest the landmark's current depth; rust marks the nearer hypothesis, blue the farther. {unit}{runs}}}

\caption{{(a) Factors around $\ell_j$ in the last global bundle adjustment; the per-image scale $s_{{{i}}}$ is fixed
during bundle adjustment and re-estimated between rounds. (b) Cost of this observation against the landmark depth in
$C_{{{i}}}$: unimodal (dashed) and max-mixture, coloured by the component it selects, which is the one nearest the
landmark's depth (normalised by $\sigma_k/w_k$); the cost jumps at a switch. {unit}{runs}}}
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
