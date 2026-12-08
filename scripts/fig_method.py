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
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator
from matplotlib.transforms import Bbox

NEAR, FAR, MIX, DARK, GREY = "#B5541F", "#22628A", "#7B4B7F", "#1F2A33", "#6B7780"
LIGHT, CAM, POINTS, MATCH = "#E8ECEF", "#D3D8DC", "#8A949B", "#F2C14E"
TITLE, LABEL, ANNOT = 8, 7.5, 7  # pt: panel titles, axis labels, annotations and ticks
LW_CURVE, LW_REF, LW_HL = 1.4, 0.8, 1.2  # curves, reference lines, highlighted frames
W, H1, H2 = 6.5, 4.25, 2.6
XB = 2.1  # in: left edge of panel (b)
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
    if np.cross(A[0], A[1]) @ R[:, 1].mean(0) > 0:  # image y points down: seen from above, not mirrored
        A[1] = -A[1]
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
                 {"fill": False, "ec": CAM, "lw": 0.4})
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
    kp, crop, (ox, oy) = arr["kp"], arr["src_crop"], arr["src_crop_origin"]
    # overview strip: input views, matches and depth, bundle adjustment, sparse reconstruction
    for x, t in zip([0.8, 2.42, 3.9, 5.55], ["Input views", "Matches and depth", "Bundle adjustment",
                                            "Sparse reconstruction"]):
        fig.text(*inch(x, H1 - 0.05), t, ha="center", va="top", fontsize=LABEL + 0.5)
    for x in (1.48, 3.2, 4.47):
        fig.add_artist(FancyArrowPatch(inch(x, H1 - 0.75), inch(x + 0.15, H1 - 0.75), arrowstyle="-|>",
                                       mutation_scale=7, color=GREY, lw=LW_REF, transform=fig.transFigure))
    ids = list(scene["ids"])
    for n, k in enumerate(("thumb_4", "thumb_3", "thumb_source")):  # the source in front
        h = 0.95 * scene[k].shape[0] / scene[k].shape[1]
        ax_t = bare(ax_(0.12 + 0.13 * n, H1 - 0.3 - 0.1 * n - h, 0.95, h), DARK if n == 2 else "white",
                    LW_HL if n == 2 else 0.8)
        ax_t.imshow(scene[k])
    st = scene["thumb_source"].shape[1] / scene["size"][ids.index(info["source"])][0]
    ax_t.add_patch(Rectangle((ox * st, oy * st), crop.shape[1] * st, crop.shape[0] * st, fill=False, ec="white",
                             lw=0.9))
    src, sec = scene["thumb_source"], scene["thumb_second"]
    st2 = sec.shape[1] / scene["size"][ids.index(info["second"])][0]
    gap = src.shape[1] // 30
    pair = np.full((max(src.shape[0], sec.shape[0]), src.shape[1] + gap + sec.shape[1], 3), 255, np.uint8)
    pair[: src.shape[0], : src.shape[1]] = src
    pair[: sec.shape[0], src.shape[1] + gap :] = sec
    h = 1.45 * pair.shape[0] / pair.shape[1]
    ax = ax_(1.7, H1 - 0.3 - h, 1.45, h)
    ax.imshow(pair)
    ax.axis("off")
    mt = scene["matches"]
    for a in mt[np.linspace(0, len(mt) - 1, min(30, len(mt))).astype(int)] if len(mt) else []:
        ax.plot([a[0] * st, a[2] * st2 + src.shape[1] + gap], [a[1] * st, a[3] * st2], color=MATCH, lw=0.3, alpha=0.6)
    pd = scene["pred_depth"]
    hd = 0.62 * pd.shape[0] / pd.shape[1]
    bare(ax_(1.7, H1 - 0.38 - h - hd, 0.62, hd)).imshow(pd, cmap="viridis")
    draw_graph(ax_(3.38, H1 - 1.4, 1.04, 1.15), rec, labels=False)
    top_down(ax_(4.65, H1 - 1.45, 1.8, 1.2), scene, info)
    # lower row: (a) source observation, (b) candidate depths, (c) reprojection in the second view
    top, s_ = H1 - 1.62, 0.9  # titles' top, square size
    titles = {}
    for x, t in ((0.15, f"(a)|Source observation in $C_{{{rec['source']['imid']}}}$"),
                 (XB, "(b)|Candidate depths"), (3.65, f"(c)|Reprojection in $C_{{{rec['second_view']['imid']}}}$")):
        titles[x] = fig.text(*inch(x, top), t.replace("|", " "), va="top", fontsize=TITLE, fontweight="bold")
    ya = top - 0.4 - s_  # top square: the RGB crop; below it the predicted depth of the same region
    ax_c = bare(ax_(0.15, ya, s_, s_))
    ax_c.imshow(crop, extent=(ox, ox + crop.shape[1], oy + crop.shape[0], oy))
    ax_c.set_title("image", pad=2)
    # the connector: from the box on the front photograph to the crop's border
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted().transform
    a = to_fig(ax_t.transData.transform((ox * st, (oy + crop.shape[0]) * st)))
    b = to_fig(ax_c.transData.transform((ox, oy + 0.12 * crop.shape[0])))
    xm = b[0] - 0.09 / W  # in the left margin, clear of the heading
    fig.add_artist(plt.Line2D([a[0], xm, xm, b[0]], [a[1], (top + 0.12) / H1, b[1], b[1]], color=GREY, lw=0.6,
                              solid_joinstyle="round"))
    (r0, c0), (cw, ch) = arr["patch_origin_cell"], arr["patch_cell_px"]
    ra, rb = int(oy / ch), int(np.ceil((oy + crop.shape[0]) / ch))  # cells covering the RGB crop
    ca, cb_ = int(ox / cw), int(np.ceil((ox + crop.shape[1]) / cw))
    dcrop = scene["pred_depth"][ra:rb, ca:cb_] * to_prior
    ax_d = bare(ax_(0.15, ya - 0.18 - s_, s_, s_))
    im = ax_d.imshow(np.where(dcrop > 0, dcrop, np.nan), extent=(ca * cw, cb_ * cw, rb * ch, ra * ch),
                     interpolation="nearest", cmap="viridis")
    ax_d.set_title("predicted depth", pad=2)
    for a in (ax_c, ax_d):  # same region in both; the fitting patch outlined, the keypoint marked
        a.set_xlim(ox, ox + crop.shape[1])
        a.set_ylim(oy + crop.shape[0], oy)
        a.add_patch(Rectangle((c0 * cw, r0 * ch), arr["patch"].shape[1] * cw, arr["patch"].shape[0] * ch,
                              fill=False, ec="white", lw=0.6))
        a.plot(*kp, "+", color="white", ms=6, mew=0.9)
    cb = fig.colorbar(im, cax=ax_(0.15 + s_ + 0.06, ya - 0.18 - s_, 0.05, s_))
    cb.ax.yaxis.set_major_locator(MaxNLocator(3))
    cb.ax.tick_params(width=0.5, length=2)
    cb.set_label(f"[{unit}]", labelpad=1)
    cb.outline.set_linewidth(0.5)
    # (b) the patch samples behind the two hypotheses
    ax_g = ax_(XB, ya - 0.18 - s_ + 0.25, 3.45 - XB, 2 * s_ + 0.18 - 0.25 + 0.15)
    sam = arr["samples"] * to_prior
    fm, fs, fw = np.array(rec["factor"]["modes"]) * u, *(np.array(rec["factor"][k]) for k in ("sigmas", "weights"))
    span = [*sam, *(fm * np.exp(-2.5 * fs)), *(fm * np.exp(2.5 * fs))]
    lo, hi = min(span) / 1.05, max(span) * 1.05
    xs = np.exp(np.linspace(np.log(lo), np.log(hi), 400))
    bumps = [bump(xs, fm[k], fs[k], fw[k]) for k in (0, 1)]
    ytop = 1.35 * max(b.max() for b in bumps)
    counts, edges = np.histogram(sam, bins=np.exp(np.linspace(np.log(lo), np.log(hi), 24)))
    ax_g.stairs(counts / counts.max() * 0.85 * ytop, edges, fill=True, color="#C3CAD0", zorder=1)  # own scale
    ax_g.set_xscale("log")
    ax_g.set_xlim(lo, hi)
    ax_g.set_ylim(0, ytop)
    for k in (0, 1):
        ax_g.fill_between(xs, bumps[k], color=comp[k][2], alpha=0.18, lw=0, zorder=2)
        ax_g.plot(xs, bumps[k], color=comp[k][2], lw=LW_CURVE, zorder=3)
    ax_g.plot([fm[0]] * 2, [0, 0.97 * ytop], color=DARK, ls=(0, (2, 1.5)), lw=0.7, zorder=4)
    if laser_depth(rec) is not None:  # the independent reference, on the axis
        ax_g.plot(laser_depth(rec), 0, "^", ms=5, color=DARK, clip_on=False, zorder=6)
    nice_ticks(ax_g, lo, hi)
    ax_g.set_yticks([])
    ax_g.spines[["top", "right", "left"]].set_visible(False)
    ax_g.set_xlabel(f"depth [{unit}] (log scale)", labelpad=1)
    taken = sum((curve_boxes(ax_g, xs[::6], b[::6]) for b in bumps), [])
    taken += curve_boxes(ax_g, np.full(30, fm[0]), np.linspace(0, 0.97 * ytop, 30))
    for k in (0, 1):
        place(ax_g, comp[k][1].replace(" ", "\n", 1), (fm[k], bumps[k].max()), taken,
              [(dx, dy, ha, "bottom") for dy in (3, 9) for dx, ha in ((0, "center"), (5, "left"), (-5, "right"))],
              lead=False, color=comp[k][2], fontsize=ANNOT)
    place(ax_g, "sampled depth", (fm[0], 0.97 * ytop), taken, [(-3, 0, "right", "top"), (3, 0, "left", "top")],
          lead=False, fontsize=ANNOT, color=DARK)
    # (c) the second view, sofa cropped off below the marks: ray, both candidates, the measured match
    sc, (sx0, sy0) = arr["sec_crop"], arr["sec_crop_origin"]
    pc, pm = arr["p_cand"], arr["p_match"]
    y_low = min(sy0 + sc.shape[0], max(pc[:, 1].max(), pm[1]) + 0.3 * sc.shape[0])
    wv = 2.75
    hv = wv * (y_low - sy0) / sc.shape[1]
    ax_v = bare(ax_(3.65, top - 0.27 - hv, wv, hv), GREY, LW_HL)
    ax_v.imshow(sc, extent=(sx0, sx0 + sc.shape[1], sy0 + sc.shape[0], sy0))
    ax_v.plot(*np.atleast_2d(arr["epipolar"]).T, color="white", lw=0.5, alpha=0.9,
              path_effects=[pe.Stroke(linewidth=1.1, foreground=GREY, alpha=0.8), pe.Normal()])
    ax_v.set_xlim(sx0, sx0 + sc.shape[1])
    ax_v.set_ylim(y_low, sy0)
    shown = [(pm, "measured match", dict(marker="x", ms=6, color="black", mew=1.4)),
             (pc[1], comp[1][1], dict(marker="D", ms=6, mfc="none", mec=comp[1][2], mew=1.6)),
             (pc[0], comp[0][1], dict(marker="o", ms=7, mfc="none", mec=comp[0][2], mew=1.6))]
    for q, _, style in shown:
        ax_v.plot(*q, ls="", **style)
    ax_v.legend([plt.Line2D([], [], ls="", **st_) for *_, st_ in shown], [t for _, t, _ in shown], loc="upper center",
                bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, handletextpad=0.1, columnspacing=1.0,
                borderaxespad=0.2, fontsize=ANNOT)
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_pipeline.{e}", dpi=300)
    plt.close(fig)


def fig_factor(rec, out, labels):
    comp = components(rec, labels)
    fig = plt.figure(figsize=(W, H2))
    draw_graph(axes_in(fig, 0.05, 0.5, 2.9, 1.82), rec)
    fig.text(0.1 / W, 2.5 / H2, "(a) Factors around one landmark", va="top", fontsize=TITLE, fontweight="bold")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc=LIGHT, mec=DARK),
          plt.Line2D([], [], marker="o", ls="", ms=3.5, color=DARK),
          plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=GREY),
          (plt.Line2D([], [], marker="o", ls="", ms=8.5, mfc="none", mec=MIX, mew=0.9),
           plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=MIX, mew=0.9)),
          plt.Line2D([], [], marker="s", ls="", ms=5, color=GREY)]
    fig.legend(hs, ["variable", "reprojection factor", "depth factor", "max-mixture depth factor",
                    "per-image scale"], loc="lower left", bbox_to_anchor=(0.05 / W, 0.0), ncol=2,
               frameon=False, handletextpad=0.2, columnspacing=1.2, labelspacing=0.3)
    # (b) the factor's likelihood of the landmark depth, one scale for both rows
    _, u, unit = units(rec)
    m, w, s = (np.array(rec["factor"][k]) for k in ("modes", "weights", "sigmas"))
    fx = rec["final_depth"] * u
    cx = compare_depth(rec) if not runs_agree(rec) else None
    span = [*(m * u * np.exp(-2.5 * s)), *(m * u * np.exp(2.5 * s)), fx] + ([cx] if cx is not None else [])
    lo, hi = min(span) / 1.05, max(span) * 1.05
    xs = np.exp(np.linspace(np.log(lo), np.log(hi), 800))
    z = np.log(xs / u)
    uni = np.exp(-0.5 * ((z - np.log(rec["read"])) / rec["read_sigma"]) ** 2) / rec["read_sigma"]
    parts = w[:, None] / s[:, None] * np.exp(-0.5 * ((z[None] - np.log(m)[:, None]) / s[:, None]) ** 2)
    k_act = parts.argmax(0)
    mix = parts.max(0)  # the max-mixture factor takes the larger weighted component
    ytop = 1.3 * max(uni.max(), mix.max())
    rows = {"unimodal": axes_in(fig, 4.2, 1.3, 2.15, 0.6), "max-mixture": axes_in(fig, 4.2, 0.55, 2.15, 0.6)}
    for name, ax in rows.items():
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, ytop)
        ax.set_yticks([])
        ax.set_ylabel("likelihood", labelpad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.12, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=LABEL,
                color=MIX if name == "max-mixture" else DARK)
        ax.axvline(fx, color=MIX, lw=LW_REF)
        if cx is not None:
            ax.axvline(cx, color=GREY, lw=LW_REF)
    au, am = rows["unimodal"], rows["max-mixture"]
    au.fill_between(xs, uni, color=LIGHT, lw=0)
    au.plot(xs, uni, color=DARK, lw=LW_REF)
    au.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for seg in np.split(np.arange(len(xs)), np.flatnonzero(np.diff(k_act)) + 1):
        col = comp[k_act[seg[0]]][2]
        am.fill_between(xs[seg], mix[seg], color=col, alpha=0.18, lw=0)
        am.plot(xs[seg], mix[seg], color=col, lw=LW_REF)
    nice_ticks(am, lo, hi)
    am.set_xlabel(f"landmark depth in $C_{{{rec['source']['imid']}}}$ [{unit}] (log scale)", labelpad=1)
    tops = [au.annotate(f"Reconstructed depth: {fx:.2f} m" if cx is None else f"max-mixture run {fx:.2f} m", (fx, 1),
                        xycoords=au.get_xaxis_transform(), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", color=MIX, fontsize=ANNOT)]
    if cx is not None:
        tops.append(au.annotate(f"unimodal run {cx:.2f} m", (cx, 1), xycoords=au.get_xaxis_transform(), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", color=GREY, fontsize=ANNOT))
    separate(fig, [a for _, a in sorted(zip([fx, cx], tops), key=lambda t: t[0])], 3.4, 6.45)
    taken = curve_boxes(am, xs[::6], mix[::6]) + sum(
        (curve_boxes(am, np.full(30, v), np.linspace(0, ytop, 30)) for v in [fx] + ([cx] if cx else [])), [])
    for k in (0, 1):  # bump names above their peaks, off the line
        place(am, comp[k][1], (m[k] * u, parts[k].max()), taken,
              [(dx, dy, ha, "bottom") for dy in (3, 9) for dx, ha in ((0, "center"), (5, "left"), (-5, "right"))],
              lead=False, color=comp[k][2], fontsize=ANNOT)
    fig.text(3.35 / W, 2.5 / H2, f"(b) Depth factor in $C_{{{rec['source']['imid']}}}$", va="top", fontsize=TITLE,
             fontweight="bold")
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
    m, s = np.array(rec["factor"]["modes"]), np.array(rec["factor"]["sigmas"])
    surf = {k: labels[k] if labels else comp[k][0] for k in (0, 1)}
    d_c, d_m = (np.linalg.norm(arr_k - rec["_p_match"]) for arr_k in rec["_p_cand"])
    closer = 0 if d_c < d_m else 1
    fx = f"{rec['final_depth'] * u:.2f}\\,m" if u else "the same depth"
    if runs_agree(rec):
        runs = (f"For this observation, both runs recover the laser-scan depth of {fx} to the reported precision."
                if rx is not None and abs(rx / (rec['final_depth'] * u) - 1) < 0.01 else
                f"For this observation, both runs reconstruct the landmark at {fx}"
                + ("." if rx is None else f"; the laser scan gives {rx:.2f}\\,m."))
    elif cx is not None:
        runs = (f"The landmark ends at {fx} in the max-mixture run and at {cx:.2f}\\,m in the unimodal run"
                + ("." if rx is None else f"; the laser scan gives {rx:.2f}\\,m."))
    else:
        runs = f"The max-mixture run reconstructs this landmark at {fx}."
    z_uni = abs(rec["unimodal_residual"])
    z_mix = abs(np.log(rec["final_depth"] / m[act]) / s[act])
    tex = rf"""% scripts/fig_method.py, run {rec['run']}, commit {rec['commit']}
\caption{{Method overview on ETH3D \emph{{{rec['scene']}}}. (a) The source observation in $C_{{{i}}}$
(\texttt{{{tt(rec['source']['name'])}}}) and its predicted depth. (b) The grey histogram shows the predicted depths
within the white square, and the dashed line marks the depth sampled at the keypoint; the curves are the two candidate
depths, {name[0]} and {name[1]}, with their uncertainty (equal weights; the histogram is on its own scale), and the
triangle marks the laser scan. (c) Both candidates projected along the source ray into $C_{{{j}}}$
(\texttt{{{tt(rec['second_view']['name'])}}}): the {surf[closer]} hypothesis projects closer to the measured match.
{unit} {runs}}}

\caption{{(a) Factors around landmark $\ell_j$; the per-image scale $s_{{{i}}}$ is estimated when the image is registered and
held fixed in bundle adjustment. (b) The factor's likelihood of the landmark depth in $C_{{{i}}}$, on the same scale in
both rows: the max-mixture factor takes the larger of its two weighted components, and the cost in bundle adjustment
is the negative logarithm. At the reconstructed depth ({fx}) the landmark is {z_uni:.1f}$\sigma$ from the unimodal
read and {z_mix:.1f}$\sigma$ from {comp[act][0]}, each in units of its own component's $\sigma$. {unit}}}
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
    captions({**rec, "_p_cand": arr["p_cand"], "_p_match": arr["p_match"]}, args.out, args.labels)
    shutil.copy(args.bundle / "record.json", args.out / "record.json")


if __name__ == "__main__":
    main()
