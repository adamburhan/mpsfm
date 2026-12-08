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
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.lines

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator
from matplotlib.transforms import Bbox

NEAR, FAR, MIX, DARK, GREY = "#B5541F", "#22628A", "#7B4B7F", "#1F2A33", "#6B7780"
LIGHT, CAM, POINTS, MATCH = "#E8ECEF", "#A7B0B6", "#8A949B", "#F2C14E"
TITLE, LABEL, ANNOT = 8, 7, 6.5  # pt: panel titles, axis labels, annotations and ticks
LW_CURVE, LW_REF, LW_HL = 1.4, 0.8, 1.2  # curves, reference lines, highlighted frames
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


def runs_agree(rec):
    """The compare run's landmark within 1 % of the max-mixture run's."""
    c = compare_depth(rec)
    return c is not None and abs(c / (rec["final_depth"] * rec["dump_to_metres"]) - 1) < 0.01


def support_text(rec, comp):
    sup = rec["reference"]["supports"]
    if isinstance(sup, int):
        return f"laser scan supports {comp[sup][0]}"
    return "" if sup == "no reference" else "laser scan does not single out one mode"


def bump(x, mode, sigma, weight):
    """Weighted normal density in log depth (the factor's likelihood of one component)."""
    return weight * np.exp(-0.5 * (np.log(x / mode) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def nice_ticks(ax, lo, hi):
    """At most three plain ticks on a log depth axis."""
    nice = [v for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30) if lo <= v <= hi]
    ax.set_xticks([nice[i] for i in np.linspace(0, len(nice) - 1, min(3, len(nice))).round().astype(int)])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(NullLocator())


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


R_, L_ = (7, 0, "left", "center"), (-7, 0, "right", "center")
_DIRS = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
         (0.7, 0.7, "left", "bottom"), (-0.7, 0.7, "right", "bottom"), (0.7, -0.7, "left", "top"),
         (-0.7, -0.7, "right", "top")]
AROUND = [(r * x, r * y, ha, va) for r in (7, 16, 26) for x, y, ha, va in _DIRS]  # rings of growing radius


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
    p = p[np.random.default_rng(0).permutation(len(p))[:6000]]  # thinned so the frustums read
    ax.scatter(*p.T, s=0.3, color=POINTS, alpha=0.8, linewidths=0, rasterized=True)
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
    i_src, i_sec = rec["source"]["imid"], rec["second_view"]["imid"]
    small, sc = arr["src_small"], arr["sec_crop"]
    cmp_d, rx = compare_depth(rec), laser_depth(rec)
    shown = [(arr["p_cand"][0], comp[0][1], dict(marker="o", ms=7, mfc="none", mec=comp[0][2], mew=1.6)),
             (arr["p_cand"][1], comp[1][1], dict(marker="D", ms=6, mfc="none", mec=comp[1][2], mew=1.6)),
             (arr["p_match"], "measured match", dict(marker="x", ms=6, color="black", mew=1.4))]
    two_runs = cmp_d is not None and not runs_agree(rec)
    if two_runs and np.isfinite(arr["p_compare"]).all():
        shown.append((arr["p_compare"], "unimodal run", dict(marker="s", ms=6, mfc="none", mec=DARK, mew=1.2)))
    shown.append((arr["p_final"], "max-mixture run" if two_runs else "reconstructed landmark",
                  dict(marker="o", ms=3.5, color=MIX, mew=0)))
    laser = "" if rx is None else f", laser scan {rx:.2f} m"
    if two_runs:
        note = f"landmark depth: max-mixture run {rec['final_depth'] * u:.2f} m, unimodal run {cmp_d:.2f} m" + laser
    elif cmp_d is not None:
        note = f"landmark depth: {rec['final_depth'] * u:.2f} m (max-mixture and unimodal runs agree)" + laser
    else:
        note = f"final estimate: {comp[rec['active']][0]}"
        note += f"; {support_text(rec, comp)}" if support_text(rec, comp) else ""
    note = textwrap.fill(note, 62)
    # zoom layout: two columns of equal height; the left width wl solves left height = right height
    mg, cgap, sub = 0.15, 0.2, 0.55  # outer margin, column gap, the squares row's gaps and colourbar
    aspect, ca = small.shape[1] / small.shape[0], sc.shape[0] / sc.shape[1]
    c_left = 0.24 + 0.12 + 0.22 + 0.15 + 0.32  # (a) title, bracket, (b) title, square titles, density axis
    c_right = 0.42 + 0.05 + 0.16 * (1 + (len(shown) > 3)) + 0.06 + 0.13 * (note.count("\n") + 1)
    avail = W - 2 * mg - cgap
    wl = (c_right + avail * ca - c_left + sub / 3) / (1 / aspect + 1 / 3 + ca)
    wr, zh = avail - wl, c_left + wl / aspect + (wl - sub) / 3  # right width, zoom content height
    dz = 0.12 + zh + 0.08 - 3.33  # the strip moves up by this much
    fh = H1 + dz
    fig = plt.figure(figsize=(W, fh))
    ax_ = lambda *b: axes_in(fig, *b)  # noqa: E731
    inch = lambda x, y: (x / W, y / fh)  # noqa: E731
    sax = lambda x, y, w, h: ax_(x, y + dz, w, h)  # noqa: E731
    sinch = lambda x, y: inch(x, y + dz)  # noqa: E731
    # overview strip
    steps = ["(i) photographs", "(ii) matches and\npredicted depth", "(iii) bundle adjustment\nwith depth factors",
             "(iv) sparse\nreconstruction"]
    for x, s in zip([0.75, 2.42, 3.9, 5.55], steps):
        fig.text(*sinch(x, 4.95), s, ha="center", va="top", fontsize=TITLE, fontweight="bold")
    for x in (1.5, 3.2, 4.47):
        fig.add_artist(FancyArrowPatch(sinch(x, 4.05), sinch(x + 0.15, 4.05), arrowstyle="-|>", mutation_scale=7,
                                       color=GREY, lw=LW_REF, transform=fig.transFigure))
    for n, (k, col) in enumerate([("thumb_4", None), ("thumb_3", None), ("thumb_second", GREY),
                                  ("thumb_source", DARK)]):
        h = 0.95 * scene[k].shape[0] / scene[k].shape[1]
        bare(sax(0.08 + 0.13 * n, 4.55 - 0.11 * n - h, 0.95, h), col or "white", LW_HL if col else 0.8).imshow(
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
    ax = sax(1.7, 4.6 - h, 1.45, h)
    ax.imshow(pair)
    ax.axis("off")
    m = scene["matches"]
    for a in m[np.linspace(0, len(m) - 1, min(30, len(m))).astype(int)] if len(m) else []:
        ax.plot([a[0] * st, a[2] * st2 + src.shape[1] + gap], [a[1] * st, a[3] * st2], color=MATCH, lw=0.3, alpha=0.6)
    for x0, img, col in ((0, src, DARK), (src.shape[1] + gap, sec, GREY)):
        ax.add_patch(Rectangle((x0, 0), img.shape[1] - 1, img.shape[0] - 1, fill=False, ec=col, lw=LW_HL))
    pd = scene["pred_depth"]
    hd = 0.62 * pd.shape[0] / pd.shape[1]
    bare(sax(1.7, 4.5 - h - hd, 0.62, hd), DARK, LW_HL).imshow(pd, cmap="viridis")
    fig.text(*sinch(2.4, 4.5 - h - hd / 2), "predicted depth\nof the source", va="center", fontsize=ANNOT,
             color=GREY)
    draw_graph(sax(3.38, 3.45, 1.04, 1.15), rec, labels=False)
    ax4 = sax(4.65, 3.4, 1.8, 1.38)
    lm = top_down(ax4, scene, info)
    # connector strip from the landmark to the zoom
    lx = fig.transFigure.inverted().transform(ax4.transData.transform(lm))[0]
    fig.add_artist(Rectangle(sinch(0.03, 3.33), 6.44 / W, 0.03 / fh, transform=fig.transFigure, color=MIX, alpha=0.35,
                             lw=0))
    fig.add_artist(ConnectionPatch(lm, (lx, (3.36 + dz) / fh), "data", "figure fraction", axesA=ax4, color=MIX, lw=0.6,
                                   alpha=0.7, shrinkA=3.5))
    fig.add_artist(Rectangle(inch(0.03, 0.02), 6.44 / W, (3.31 + dz) / fh, transform=fig.transFigure, fill=False,
                             ec=LIGHT, lw=1.0))
    xl, xr, top = mg, mg + wl + cgap, 0.12 + zh
    fig.text(*inch(xl, top), "(a) Where is the feature?", va="top", fontsize=TITLE, fontweight="bold")
    fig.text(*inch(xr, top), "(c) Which hypothesis do the\nother views support?", va="top", fontsize=TITLE,
             fontweight="bold")
    kp = arr["kp"]
    # (a) source image with the crop's box, zoom lines from the box onto a bracket over the squares row
    cs = float(arr["src_scale"])
    hs = wl / aspect
    ys = top - 0.24 - hs
    ax_s = bare(ax_(xl, ys, wl, hs), DARK, LW_HL)
    ax_s.imshow(small)
    ax_s.text(0.03, 0.96, f"$C_{{{i_src}}}$", transform=ax_s.transAxes, fontsize=LABEL, color="white", va="top")
    crop, (ox, oy) = arr["src_crop"], arr["src_crop_origin"]
    ax_s.add_patch(Rectangle((ox * cs, oy * cs), crop.shape[1] * cs, crop.shape[0] * cs, fill=False, ec="white",
                             lw=0.9))
    yb = ys - 0.08  # bracket
    for xa, xf in ((ox, xl), (ox + crop.shape[1], xl + wl)):
        fig.add_artist(ConnectionPatch((xa * cs, (oy + crop.shape[0]) * cs), (xf / W, yb / fh), "data",
                                       "figure fraction", axesA=ax_s, color=GREY, lw=0.6))
    fig.add_artist(matplotlib.lines.Line2D([xl / W, xl / W, (xl + wl) / W, (xl + wl) / W],
                                           [(yb - 0.04) / fh, yb / fh, yb / fh, (yb - 0.04) / fh], color=GREY,
                                           lw=0.6))
    fig.text(*inch(xl, yb - 0.04), "(b) Two depth hypotheses", va="top", fontsize=TITLE, fontweight="bold")
    # (b) three equal squares: RGB crop, predicted depth at the fit's sampling resolution, the two-mode model
    sq = (wl - sub) / 3
    y0 = yb - 0.04 - 0.22 - 0.15 - sq
    ax_c = bare(ax_(xl, y0, sq, sq))
    ax_c.imshow(crop, extent=(ox, ox + crop.shape[1], oy + crop.shape[0], oy))
    ax_c.plot(*kp, "+", color="white", ms=7, mew=1.0)
    ax_c.set_title("image", pad=2)
    valid, disk = arr["patch_valid"], arr["patch_disk"]
    (r0, c0), (cw, ch) = arr["patch_origin_cell"], arr["patch_cell_px"]
    ext = (c0 * cw, (c0 + valid.shape[1]) * cw, (r0 + valid.shape[0]) * ch, r0 * ch)
    ax_d = bare(ax_(xl + sq + 0.08, y0, sq, sq))
    im = ax_d.imshow(np.where(valid, arr["patch"] * to_prior, np.nan), extent=ext, interpolation="nearest",
                     cmap="viridis")
    for i, j in zip(*np.nonzero(~valid | ~disk)):  # hatched: invalid; veiled: valid but outside the fit's disk
        cell = (ext[0] + j * cw, ext[3] + i * ch)
        ax_d.add_patch(Rectangle(cell, cw, ch, fc="white", ec=GREY, lw=0, hatch="////") if not valid[i, j] else
                       Rectangle(cell, cw, ch, fc="white", alpha=0.55, lw=0))
    ax_d.plot(*kp, "+", color="white", ms=7, mew=1.0)
    ax_d.set_title("predicted depth", pad=2)
    cb = fig.colorbar(im, cax=ax_(xl + 2 * sq + 0.12, y0, 0.05, sq))
    cb.ax.yaxis.set_major_locator(MaxNLocator(3))
    cb.ax.tick_params(width=0.5, length=2)
    cb.set_label(f"[{unit}]", labelpad=1)
    cb.outline.set_linewidth(0.5)
    ax_g = ax_(xl + wl - sq, y0, sq, sq)  # bumps in log depth (factor's sigmas, weights), a rug of the samples
    sam = arr["samples"] * to_prior
    fm, fs, fw = np.array(rec["factor"]["modes"]) * u, *(np.array(rec["factor"][k]) for k in ("sigmas", "weights"))
    span = [*sam, *(fm * np.exp(-2.5 * fs)), *(fm * np.exp(2.5 * fs))] + ([rx] if rx is not None else [])
    lo, hi = min(span) / 1.05, max(span) * 1.05
    xs = np.exp(np.linspace(np.log(lo), np.log(hi), 400))
    bumps = [bump(xs, fm[k], fs[k], fw[k]) for k in (0, 1)]
    ax_g.set_xscale("log")
    ax_g.set_xlim(lo, hi)
    ax_g.set_ylim(0, 1.45 * max(b.max() for b in bumps))
    ax_g.set_title("two-mode model", pad=2)
    for k in (0, 1):
        ax_g.fill_between(xs, bumps[k], color=comp[k][2], alpha=0.18, lw=0)
        ax_g.plot(xs, bumps[k], color=comp[k][2], lw=LW_REF)
    ax_g.plot([fm[0]] * 2, [0, bumps[0].max()], color=DARK, ls=(0, (2, 1.5)), lw=0.6)  # the read, up to d_1's peak
    tr = ax_g.get_xaxis_transform()
    ax_g.vlines(sam, 0.05, 0.13, transform=tr, color=GREY, lw=0.4)
    if rx is not None:
        ax_g.plot(rx, 0, "^", ms=4.5, color=DARK, transform=tr, clip_on=False, zorder=5)
    nice_ticks(ax_g, lo, hi)
    ax_g.set_yticks([])
    ax_g.spines[["top", "right", "left"]].set_visible(False)
    ax_g.set_xlabel(f"depth [{unit}]", labelpad=1)
    peaks = [ax_g.annotate(comp[k][1].replace(" ", "\n", 1), (fm[k], bumps[k].max()), xytext=(0, 2),
                           textcoords="offset points", ha="center", va="bottom", color=comp[k][2], fontsize=ANNOT,
                           linespacing=1) for k in (0, 1)]
    separate(fig, [peaks[k] for k in np.argsort(fm)], xl + wl - sq - 0.05, xl + wl + 0.15)
    taken = sum((curve_boxes(ax_g, xs[::8], b[::8]) for b in bumps), [])
    taken += [Text.get_window_extent(a, fig.canvas.get_renderer()) for a in peaks]
    place(ax_g, "read", (fm[0], 0.45 * ax_g.get_ylim()[1]), taken, [R_, L_, (12, 0, "left", "center"),
                                                                   (-12, 0, "right", "center")],
          lead=False, fontsize=ANNOT - 1, color=DARK)
    # (c) second view: source ray and markers, the marker legend, the runs' note
    sx0, sy0 = arr["sec_crop_origin"]
    hv = wr * ca
    ax_v = bare(ax_(xr, top - 0.42 - hv, wr, hv), GREY, LW_HL)
    ax_v.imshow(sc, extent=(sx0, sx0 + sc.shape[1], sy0 + sc.shape[0], sy0))
    ax_v.plot(*np.atleast_2d(arr["epipolar"]).T, color="white", lw=0.7,
              path_effects=[pe.Stroke(linewidth=1.7, foreground=DARK), pe.Normal()])
    ax_v.set_xlim(sx0, sx0 + sc.shape[1])
    ax_v.set_ylim(sy0 + sc.shape[0], sy0)
    for q, _, style in shown:
        ax_v.plot(*q, ls="", **style)
    ax_v.text(0.03, 0.96, f"$C_{{{i_sec}}}$", transform=ax_v.transAxes, fontsize=LABEL, color="white", va="top")
    ax_v.legend([plt.Line2D([], [], ls="", **st) for *_, st in shown], [t for _, t, _ in shown], loc="upper center",
                bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.8,
                labelspacing=0.3, borderaxespad=0.2, fontsize=ANNOT)
    fig.text(*inch(xr + wr / 2, 0.12), note, ha="center", va="bottom", fontsize=ANNOT, linespacing=1.1)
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
    # (b) the depth factor as a likelihood over the landmark depth: unimodal row above, max-mixture row below
    _, u, unit = units(rec)
    m, w, s = (np.array(rec["factor"][k]) for k in ("modes", "weights", "sigmas"))
    fx, rx = rec["final_depth"] * u, laser_depth(rec)
    cx = compare_depth(rec) if not runs_agree(rec) else None
    span = [*(m * u * np.exp(-2.5 * s)), *(m * u * np.exp(2.5 * s)), fx] + [d for d in (cx, rx) if d is not None]
    lo, hi = min(span) / 1.05, max(span) * 1.05
    xs = np.exp(np.linspace(np.log(lo), np.log(hi), 600))
    uni = bump(xs, rec["read"] * u, rec["read_sigma"], 1.0)
    mix = [bump(xs, m[k] * u, s[k], w[k]) for k in (0, 1)]
    act = rec["active"]
    rows = {"unimodal": axes_in(fig, 4.15, 1.3, 2.2, 0.62), "max-mixture": axes_in(fig, 4.15, 0.55, 2.2, 0.62)}
    ytop = 1.6 * max(uni.max(), *(b.max() for b in mix))
    for name, ax in rows.items():
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, ytop)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.text(-0.04, 0.3, name, transform=ax.transAxes, ha="right", va="center", fontsize=LABEL,
                color=MIX if name == "max-mixture" else DARK)
        ax.axvline(fx, color=MIX, lw=LW_REF)
        if cx is not None:
            ax.axvline(cx, color=GREY, lw=LW_REF)
    au, am = rows["unimodal"], rows["max-mixture"]
    au.fill_between(xs, uni, color=LIGHT, lw=0)
    au.plot(xs, uni, color=DARK, lw=LW_REF)
    au.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for k in (0, 1):
        am.fill_between(xs, mix[k], color=comp[k][2], alpha=0.18, lw=0)
        am.plot(xs, mix[k], color=comp[k][2], lw=LW_REF)
    nice_ticks(am, lo, hi)
    am.set_xlabel(f"landmark depth in $C_{{{rec['source']['imid']}}}$ [{unit}]", labelpad=1)
    if rx is not None:  # triangle on the axis, its name between the axis and the tick labels
        am.plot(rx, 0, "^", ms=5, color=DARK, transform=am.get_xaxis_transform(), clip_on=False, zorder=5)
        am.annotate("laser scan", (rx, 0), xycoords=am.get_xaxis_transform(), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize=ANNOT)
        am.tick_params(axis="x", direction="in", pad=11)
    tops = [au.annotate("max-mixture run" if cx is not None else "reconstructed landmark", (fx, 1),
                        xycoords=au.get_xaxis_transform(), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", color=MIX, fontsize=ANNOT)]
    if cx is not None:
        tops.append(au.annotate("unimodal run", (cx, 1), xycoords=au.get_xaxis_transform(), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", color=GREY, fontsize=ANNOT))
    separate(fig, [a for _, a in sorted(zip([fx, cx], tops), key=lambda t: t[0])], 3.4, 6.45)
    lines = [fx] + ([cx] if cx is not None else [])
    # bump names and the distance of the landmark from each factor, beside the line, off the bumps
    taken_m = sum((curve_boxes(am, xs[::6], b[::6]) for b in mix), [])
    taken_m += sum((curve_boxes(am, np.full(30, v), np.linspace(0, ytop, 30)) for v in lines), [])
    for k in (0, 1):
        place(am, comp[k][1], (m[k] * u, mix[k].max()), taken_m,
              [(dx, dy, ha, "bottom") for dy in (4, 10) for dx, ha in ((0, "center"), (5, "left"), (-5, "right"))],
              lead=False, color=comp[k][2], fontsize=ANNOT)

    def beside(ax, text, mode, taken, col):  # at the top of the row beside the line, away from the bump if room
        first = [(-5, -3, "right", "top"), (5, -3, "left", "top")][:: 1 if mode > fx else -1]
        place(ax, text, (fx, ytop), taken, first + [(o[0], o[1] - dy, o[2], o[3]) for dy in (8, 16) for o in first],
              lead=False, fontsize=ANNOT, color=col)

    z_mix = abs(np.log(rec["final_depth"] / m[act]) / s[act])
    beside(am, f"{z_mix:.1f}$\\sigma$ from {comp[act][0]}", m[act] * u, taken_m, MIX)
    taken_u = curve_boxes(au, xs[::6], uni[::6]) + sum(
        (curve_boxes(au, np.full(30, v), np.linspace(0, ytop, 30)) for v in lines), [])
    beside(au, f"{abs(rec['unimodal_residual']):.1f}$\\sigma$ from the read", rec["read"] * u, taken_u, DARK)
    fig.text(3.35 / W, 2.5 / H2, "(b) depth factor of this observation", va="top", fontsize=TITLE, fontweight="bold")
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_factor.{e}", dpi=300)
    plt.close(fig)


def captions(rec, out, labels):
    comp = components(rec, labels)
    name = {k: comp[k][0] + (f" ({labels[k]})" if labels else "") for k in (0, 1)}
    i, j = rec["source"]["imid"], rec["second_view"]["imid"]
    tt = lambda n: n.replace("_", r"\_")  # noqa: E731
    act, u = rec["active"], rec["dump_to_metres"]
    unit = ("Depths are predicted depth times the per-image scale, in metres of the laser scan." if u else
            "Depths are predicted depth times the per-image scale, in bundle-adjustment units (no laser scan).")
    rx, cx = laser_depth(rec), compare_depth(rec)
    laser = "" if rx is None else f" (laser scan {rx:.2f}\\,m)"
    z_uni = abs(rec["unimodal_residual"])
    m, s = np.array(rec["factor"]["modes"]), np.array(rec["factor"]["sigmas"])
    z_mix = abs(np.log(rec["final_depth"] / m[act]) / s[act])
    at = f"{rec['final_depth'] * u:.2f}\\,m" if u else "the reconstructed depth"
    if runs_agree(rec):
        runs = (f" The landmark is constrained by {len(rec['track'])} views and ends at {at} in both the max-mixture "
                f"and the unimodal run{laser}; what changes is the cost of this depth observation there: "
                f"{0.5 * z_uni**2:.0f} with the unimodal factor, {0.5 * z_mix**2:.1f} with the max-mixture factor.")
    elif cx is not None:
        runs = (f" The landmark ends at {at} in the max-mixture run and at {cx:.2f}\\,m in the unimodal run{laser}; "
                f"at {at} the depth observation costs {0.5 * z_uni**2:.0f} with the unimodal factor and "
                f"{0.5 * z_mix**2:.1f} with the max-mixture factor.")
    else:
        runs = f" The max-mixture run ends at {at} on {comp[act][0]}{laser}."
    tex = rf"""% scripts/fig_method.py, run {rec['run']}, commit {rec['commit']}
\caption{{Method overview on ETH3D \emph{{{rec['scene']}}}: photographs, matches and predicted depth, bundle adjustment
with depth factors, and the reconstruction from above. (a) The keypoint in $C_{{{i}}}$
(\texttt{{{tt(rec['source']['name'])}}}); (b) its image patch, the predicted depth, and the two-mode depth model of this observation: {name[0]} is the read at
the keypoint (dashed), {name[1]} the second mode; component widths combine the spread of the patch samples (grey
ticks) and the predicted depth uncertainty, weights are equal; (c) two-view geometry in $C_{{{j}}}$
(\texttt{{{tt(rec['second_view']['name'])}}}): both hypotheses projected along the source ray against the measured
match and the reconstructed landmark. Rust marks the nearer hypothesis, blue the farther. {unit}{runs}}}

\caption{{(a) Factors around $\ell_j$ in the last global bundle adjustment; the per-image scale $s_{{{i}}}$ is fixed
during bundle adjustment and re-estimated between rounds. (b) The depth factor of this observation as a likelihood
over the landmark depth in $C_{{{i}}}$, unimodal above and max-mixture below; its cost is the negative logarithm, and
bundle adjustment uses the component nearest the landmark. At the reconstructed landmark the unimodal factor is
{z_uni:.1f}$\sigma$ from the read, the max-mixture factor {z_mix:.1f}$\sigma$ from {comp[act][0]}. {unit}{runs}}}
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
