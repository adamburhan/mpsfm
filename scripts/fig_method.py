"""Method figures from a bundle written by fig_method_data.py: fig_pipeline (overview strip and zoom on one feature)
and fig_factor (factor-graph neighbourhood and the cost of one depth observation). Pure numpy/matplotlib/PIL.

Usage: python scripts/fig_method.py --bundle <out>/<imid>_<p2d> --scene <out> --out <dir>
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullFormatter

NEAR, FAR, MIX, DARK, GREY = "#B5541F", "#22628A", "#7B4B7F", "#1F2A33", "#6B7780"
LIGHT, MATCH = "#E8ECEF", "#F2C14E"
COST_CLIP = 12.5  # 0.5 * 5^2
W, H1, H2 = 6.5, 5.0, 2.6
BOX = dict(fc="white", ec="none", pad=0.6, alpha=0.8)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": DARK, "text.color": DARK,
    "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "xtick.major.width": 0.6,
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


def symbols(modes):
    """Near/far symbol and colour per mode index."""
    near = int(np.argmin(modes))
    return {near: ("d_1", NEAR), 1 - near: ("d_2", FAR)}


def mixture_cost(z, modes, sigmas, weights):
    """Max-mixture cost and active component per depth (LogScaledMaxMixDepthErrorCostFunction, s = 0, trivial loss)."""
    wh = (np.log(z)[:, None] - np.log(modes)[None]) / sigmas[None]
    k = np.argmin(wh**2 + 2 * np.log(sigmas / weights)[None], axis=1)
    return 0.5 * wh[np.arange(len(z)), k] ** 2, k


def log_ticks(ax, lo, hi, n):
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
                ax.text(sq[0], sq[1] - 0.06, "fixed during BA,\nre-estimated\nbetween rounds", color=GREY,
                        ha="center", va="top", fontsize=6.5, linespacing=1.1)
        ax.plot(*cam, "o", ms=ms, mfc=LIGHT, mec=DARK, mew=0.8, zorder=4)
        if labels:
            ax.text(*cam, r"$C_{%d}$" % fi["imid"], ha="center", va="center", fontsize=7.5, zorder=5)
    ax.plot(*lm, "o", ms=ms, mfc=LIGHT, mec=DARK, mew=0.8, zorder=4)
    if labels:
        ax.text(*lm, r"$\ell_j$", ha="center", va="center", fontsize=8, zorder=5)


def top_down(ax, scene, info):
    """Orthographic view from above (mean camera up): points, all camera frustums, landmark ring."""
    R, C = scene["R"], -np.einsum("nji,nj->ni", scene["R"], scene["t"])
    up = -R[:, 1].mean(0)
    up /= np.linalg.norm(up)
    right = R[:, 0].mean(0) - up * (R[:, 0].mean(0) @ up)
    right /= np.linalg.norm(right)
    A = np.stack([right, np.cross(up, right)])  # x: camera right, y: viewing direction
    p, c2 = scene["xyz"] @ A.T, C @ A.T
    med = np.median(p, 0)
    keep = np.all(np.abs(p - med) < 5 * np.median(np.abs(p - med), 0) + 1e-6, axis=1)
    ax.scatter(*p[keep].T, s=0.5, c=scene["rgb"][keep] / 255, linewidths=0, rasterized=True)
    span = np.ptp(np.vstack([p[keep], c2]), axis=0).max()
    for Ri, ci, i in zip(R, C, scene["ids"]):
        hl = {info["source"]: DARK, info["second"]: GREY}.get(int(i))
        tri = np.array([ci, ci + 0.07 * span * (Ri[2] + 0.6 * Ri[0]), ci + 0.07 * span * (Ri[2] - 0.6 * Ri[0])])
        ax.add_patch(Polygon(tri @ A.T, closed=True, fill=False, ec=hl or GREY, lw=1.1 if hl else 0.4,
                             alpha=1 if hl else 0.6))
    lm = scene["landmark"] @ A.T
    ax.plot(*lm, "o", ms=7, mfc="none", mec=MIX, mew=1.1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    return lm


def fig_pipeline(rec, arr, scene, info, out):
    fig = plt.figure(figsize=(W, H1))
    ax_ = lambda *b: axes_in(fig, *b)  # noqa: E731
    inch = lambda x, y: (x / W, y / H1)  # noqa: E731
    # overview strip
    steps = ["(i) photographs", "(ii) matches and\npredicted depth", "(iii) bundle adjustment\nwith depth factors",
             "(iv) sparse reconstruction"]
    for x, s in zip([0.7, 2.4, 4.1, 5.72], steps):
        fig.text(*inch(x, 4.95), s, ha="center", va="top")
    for x in (1.5, 3.22, 4.82):
        fig.add_artist(FancyArrowPatch(inch(x, 4.05), inch(x + 0.17, 4.05), arrowstyle="-|>", mutation_scale=7,
                                       color=GREY, lw=0.8, transform=fig.transFigure))
    for n, (k, col) in enumerate([("thumb_4", None), ("thumb_3", None), ("thumb_second", GREY),
                                  ("thumb_source", DARK)]):
        h = 0.95 * scene[k].shape[0] / scene[k].shape[1]
        bare(ax_(0.1 + 0.13 * n, 4.5 - 0.11 * n - h, 0.95, h), col or "white", 1.3 if col else 0.8).imshow(scene[k])
    src, sec = scene["thumb_source"], scene["thumb_second"]
    ids = list(scene["ids"])
    st = src.shape[1] / scene["size"][ids.index(info["source"])][0]
    st2 = sec.shape[1] / scene["size"][ids.index(info["second"])][0]
    gap = src.shape[1] // 30
    pair = np.full((max(src.shape[0], sec.shape[0]), src.shape[1] + gap + sec.shape[1], 3), 255, np.uint8)
    pair[: src.shape[0], : src.shape[1]] = src
    pair[: sec.shape[0], src.shape[1] + gap :] = sec
    h = 1.45 * pair.shape[0] / pair.shape[1]
    ax = ax_(1.72, 4.52 - h, 1.45, h)
    ax.imshow(pair)
    ax.axis("off")
    m = scene["matches"]
    for a in m[np.linspace(0, len(m) - 1, min(50, len(m))).astype(int)] if len(m) else []:
        ax.plot([a[0] * st, a[2] * st2 + src.shape[1] + gap], [a[1] * st, a[3] * st2], color=MATCH, lw=0.35)
    for x0, img, col in ((0, src, DARK), (src.shape[1] + gap, sec, GREY)):
        ax.add_patch(Rectangle((x0, 0), img.shape[1] - 1, img.shape[0] - 1, fill=False, ec=col, lw=1.3))
    pd = scene["pred_depth"]
    hd = 0.62 * pd.shape[0] / pd.shape[1]
    bare(ax_(1.72, 4.42 - h - hd, 0.62, hd), DARK, 1.3).imshow(pd, cmap="viridis")
    fig.text(*inch(2.4, 4.42 - h - hd / 2), "predicted depth\nof the source", va="center", fontsize=7, color=GREY)
    draw_graph(ax_(3.4, 3.45, 1.4, 1.1), rec, labels=False)
    ax4 = ax_(5.0, 3.45, 1.45, 1.15)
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
    for x, t in zip([0.12, 2.75, 4.65], ["(a) Where is the feature?", "(b) What does the second\nhypothesis add?",
                                         "(c) What evidence does\nanother view provide?"]):
        fig.text(*inch(x, 3.25), t, va="top", fontsize=8, fontweight="bold")
    kp = arr["kp"]
    # (a) source image, RGB crop and depth patch at the sampling resolution of the fit
    small, cs = arr["src_small"], float(arr["src_scale"])
    hs = 2.1 * small.shape[0] / small.shape[1]
    ax_s = bare(ax_(0.12, 2.85 - hs, 2.1, hs), DARK, 1.3)
    ax_s.imshow(small)
    ax_s.text(0.02, 0.03, rec["source"]["name"], transform=ax_s.transAxes, fontsize=6.5, color="white")
    crop, (ox, oy) = arr["src_crop"], arr["src_crop_origin"]
    ax_s.add_patch(Rectangle((ox * cs, oy * cs), crop.shape[1] * cs, crop.shape[0] * cs, fill=False, ec="white",
                             lw=0.9))
    ax_c = bare(ax_(0.12, 0.15, 0.9, 0.9))
    ax_c.imshow(crop, extent=(ox, ox + crop.shape[1], oy + crop.shape[0], oy))
    ax_c.plot(*kp, "+", color="white", ms=8, mew=1.1)
    ax_c.set_title("image", pad=2)
    for xa in (ox, ox + crop.shape[1]):
        fig.add_artist(ConnectionPatch((xa * cs, (oy + crop.shape[0]) * cs), (xa, oy), "data", "data", axesA=ax_s,
                                       axesB=ax_c, color=GREY, lw=0.5))
    valid, disk = arr["patch_valid"], arr["patch_disk"]
    (r0, c0), (cw, ch) = arr["patch_origin_cell"], arr["patch_cell_px"]
    ext = (c0 * cw, (c0 + valid.shape[1]) * cw, (r0 + valid.shape[0]) * ch, r0 * ch)
    ax_d = bare(ax_(1.12, 0.15, 0.9, 0.9))
    im = ax_d.imshow(np.where(valid, arr["patch"], np.nan), extent=ext, interpolation="nearest", cmap="viridis")
    for i, j in zip(*np.nonzero(~valid | ~disk)):  # hatched: invalid; veiled: valid but outside the fit's disk
        cell = (ext[0] + j * cw, ext[3] + i * ch)
        ax_d.add_patch(Rectangle(cell, cw, ch, fc="white", ec=GREY, lw=0, hatch="////") if not valid[i, j] else
                       Rectangle(cell, cw, ch, fc="white", alpha=0.55, lw=0))
    ax_d.plot(*kp, "+", color="white", ms=8, mew=1.1)
    ax_d.set_title(f"depth ({cw:.0f} px cells)", pad=2)
    cb = fig.colorbar(im, cax=ax_(2.06, 0.15, 0.06, 0.9))
    cb.ax.yaxis.set_major_locator(MaxNLocator(3))
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.set_label("[m]", fontsize=7, labelpad=1)
    cb.outline.set_linewidth(0.5)
    # (b) patch samples and the fitted components, in prior units
    ax_h = ax_(3.08, 0.45, 1.4, 2.3)
    sam = arr["samples"]
    fm, fw, fsg = (np.array(rec["fitted"][k]) for k in ("modes", "weights", "sigmas"))
    lo, hi = min(sam.min(), fm.min()) / 1.15, max(sam.max(), fm.max()) * 1.15
    bins = np.linspace(np.log(lo), np.log(hi), 30)
    ax_h.hist(sam, bins=np.exp(bins), color=LIGHT, ec=GREY, lw=0.4)
    xs = np.exp(np.linspace(bins[0], bins[-1], 400))
    for k, (sym, col) in symbols(fm).items():
        g = len(sam) * (bins[1] - bins[0]) * fw[k] * np.exp(-0.5 * (np.log(xs / fm[k]) / fsg[k]) ** 2)
        g /= fsg[k] * np.sqrt(2 * np.pi)
        ax_h.plot(xs, g, color=col, lw=1.2)
        ax_h.annotate(f"${sym}$\n$w$={fw[k]:.2f}\n$\\sigma$={fsg[k]:.3f}", (fm[k], g.max()), xytext=(0, 3),
                      textcoords="offset points", color=col, ha="center", va="bottom", fontsize=6.5, linespacing=1,
                      bbox=BOX)
    ax_h.set_ylim(0, ax_h.get_ylim()[1] * 1.5)
    rp = rec["read_prior_units"]
    ax_h.axvline(rp, color=DARK, ls=(0, (3, 2)), lw=0.8)
    left = rp > np.sqrt(lo * hi)
    ax_h.text(rp, 0.99, "unimodal\nread " if left else " unimodal\n read", transform=ax_h.get_xaxis_transform(),
              fontsize=6.5, va="top", ha="right" if left else "left", linespacing=1)
    sup = rec["reference"]["supports"]
    if isinstance(sup, int) and rec["dump_to_metres"]:
        refm = np.array(rec["reference"]["depths_m"])
        target = rec["factor"]["modes"][sup] * rec["dump_to_metres"]
        rx = refm[np.argmin(np.abs(np.log(refm / target)))] / rec["dump_to_metres"] * rp / rec["read"]  # prior units
        ax_h.plot(rx, 0, "^", ms=5, color=DARK, clip_on=False, transform=ax_h.get_xaxis_transform(), zorder=5)
        ax_h.annotate("laser scan", (rx, 0), xytext=(-5, 1), textcoords="offset points", ha="right", fontsize=6.5,
                      xycoords=ax_h.get_xaxis_transform(), bbox=BOX)
    log_ticks(ax_h, lo, hi, 5)
    ax_h.set_xlim(lo, hi)
    ax_h.set_xlabel("predicted depth [m]", labelpad=1)
    ax_h.set_ylabel("patch samples", labelpad=1)
    # (c) second view: source ray, both candidates, the measured match
    sc, (sx0, sy0) = arr["sec_crop"], arr["sec_crop_origin"]
    wv = 1.75
    hv = wv * sc.shape[0] / sc.shape[1]
    ax_v = bare(ax_(4.68, 2.85 - hv, wv, hv), GREY, 1.3)
    ax_v.imshow(sc, extent=(sx0, sx0 + sc.shape[1], sy0 + sc.shape[0], sy0))
    ax_v.plot(*arr["epipolar"].T, ls=(0, (3, 2)), color="white", lw=0.8)
    ax_v.text(0.02, 0.97, rec["second_view"]["name"], transform=ax_v.transAxes, fontsize=6.5, color="white",
              va="top")
    nm = symbols(rec["factor"]["modes"])
    for k, mk in ((0, "o"), (1, "D")):
        sym, col = nm[k]
        ax_v.plot(*arr["p_cand"][k], mk, ms=7 if mk == "o" else 6, mfc="none", mec=col, mew=1.6)
        ax_v.annotate(f"${sym}$", arr["p_cand"][k], xytext=(0, 7), textcoords="offset points", color=col,
                      ha="center", fontsize=8.5, bbox=BOX)
    ax_v.plot(*arr["p_match"], "x", color="black", ms=6, mew=1.4)
    ax_v.annotate("match", arr["p_match"], xytext=(0, -8), textcoords="offset points", ha="center", va="top",
                  fontsize=6.5, bbox=BOX)
    ax_v.set_xlim(sx0, sx0 + sc.shape[1])
    ax_v.set_ylim(sy0 + sc.shape[0], sy0)
    bar = 10 * max(1, int(sc.shape[1] / 50))
    bx, by = sx0 + 0.06 * sc.shape[1], sy0 + 0.92 * sc.shape[0]
    ax_v.plot([bx, bx + bar], [by, by], color="white", lw=2, solid_capstyle="butt")
    ax_v.text(bx + bar / 2, by - 0.025 * sc.shape[0], f"{bar} px", color="white", ha="center", fontsize=6.5)
    sym, col = nm[rec["active"]]
    fig.text(*inch(4.68 + wv / 2, 2.72 - hv), f"active at the final estimate: ${sym}$", ha="center", va="top",
             color=col)
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_pipeline.{e}", dpi=300)
    plt.close(fig)


def fig_factor(rec, out):
    fig = plt.figure(figsize=(W, H2))
    draw_graph(axes_in(fig, 0.05, 0.3, 2.9, 2.0), rec)
    fig.text(0.1 / W, 2.5 / H2, "(a) factors around one landmark", va="top", fontsize=8, fontweight="bold")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc=LIGHT, mec=DARK, label="variable"),
          plt.Line2D([], [], marker="o", ls="", ms=3.5, color=DARK, label="reprojection factor"),
          plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=GREY, label="depth factor")]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.1 / W, 0.0), ncol=3, frameon=False,
               handletextpad=0.2, columnspacing=1.0)
    # (b) cost of this observation against the landmark depth in the source camera
    u = rec["dump_to_metres"] or 1.0
    m, w, s = (np.array(rec["factor"][k]) for k in ("modes", "weights", "sigmas"))
    lo, hi = m.min() * u / 1.5, m.max() * u * 1.5
    x = np.exp(np.linspace(np.log(lo), np.log(hi), 3000))
    mix, k = mixture_cost(x / u, m, s, w)
    uni = 0.5 * (np.log(x / u / rec["read"]) / rec["read_sigma"]) ** 2
    breaks = np.flatnonzero(np.diff(k)) + 1
    top = max([COST_CLIP] + [1.4 * max(mix[b - 1], mix[b]) for b in breaks])  # keep the switch on the plot
    ax = axes_in(fig, 3.75, 0.45, 2.65, 1.75)
    nm = symbols(m)
    for seg in np.split(np.arange(len(x)), breaks):
        ax.plot(x[seg], mix[seg], color=nm[k[seg[0]]][1], lw=1.6, solid_capstyle="butt")
    ax.plot(x, uni, color=DARK, ls=(0, (3, 2)), lw=0.9, zorder=4)
    for b in breaks:
        ax.plot([x[b]] * 2, [mix[b - 1], mix[b]], color=MIX, lw=0.8)
        ax.annotate(f"switch: jump of {abs(mix[b] - mix[b - 1]):.2f},\nthe normaliser only selects",
                    (x[b], max(mix[b - 1], mix[b])), xytext=(-5, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=6.5, color=MIX, linespacing=1, bbox=BOX)
    for kk, (sym, col) in nm.items():
        ax.annotate(f"${sym}$", (m[kk] * u, 0), xytext=(0, 4), textcoords="offset points", color=col, ha="center",
                    va="bottom", fontsize=8.5, bbox=BOX)
    fx = rec["final_depth"] * u
    sym, col = nm[rec["active"]]
    ax.axvline(fx, color=col, lw=0.7, ls=(0, (1, 1.5)))
    ax.annotate(f"final depth, ${sym}$ active", (fx, 0.2 * top), xytext=(2, 0), textcoords="offset points",
                rotation=90, rotation_mode="anchor", ha="left", va="top", color=col, fontsize=7)
    log_ticks(ax, lo, hi, 6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, top)
    ax.set_xlabel(f"landmark depth in the source camera [{'m' if rec['dump_to_metres'] else 'BA units'}]", labelpad=1)
    ax.set_ylabel("cost", labelpad=1)
    ax.legend(handles=[plt.Line2D([], [], color=DARK, ls=(0, (3, 2)), lw=0.9, label="unimodal"),
                       plt.Line2D([], [], color=NEAR, lw=1.6, label=r"max-mixture, $d_1$ active"),
                       plt.Line2D([], [], color=FAR, lw=1.6, label=r"max-mixture, $d_2$ active")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, handlelength=1.6,
              columnspacing=0.8, handletextpad=0.3, fontsize=6.5)
    fig.text(3.35 / W, 2.5 / H2, "(b) cost of this depth observation", va="top", fontsize=8, fontweight="bold")
    for e in ("pdf", "png"):
        fig.savefig(out / f"fig_factor.{e}", dpi=300)
    plt.close(fig)


def captions(rec, out):
    nm = symbols(rec["factor"]["modes"])
    i, j = rec["source"]["imid"], rec["second_view"]["imid"]
    sup = rec["reference"]["supports"]
    ref = (f"the laser scan (triangle) supports ${nm[sup][0]}$" if isinstance(sup, int) else
           "no laser-scan reference is available here" if sup == "no reference" else
           "the laser scan does not single out one mode")
    act = nm[rec["active"]][0]
    u = rec["dump_to_metres"]
    fin = f" at {rec['final_depth'] * u:.2f}\\,m" if u else ""
    tt = lambda s: s.replace("_", r"\_")  # noqa: E731
    tex = rf"""% scripts/fig_method.py, run {rec['run']}, commit {rec['commit']}
\caption{{Method overview on ETH3D \emph{{{rec['scene']}}}. Top: (i) input photographs, (ii) matches and the predicted
depth, (iii) bundle adjustment with depth factors, (iv) the sparse reconstruction with the source camera $C_{{{i}}}$
(\texttt{{{tt(rec['source']['name'])}}}, dark outline) and the second view $C_{{{j}}}$
(\texttt{{{tt(rec['second_view']['name'])}}}, grey outline); the purple ring marks landmark $\ell_j$.
Bottom: (a) the keypoint and the depth patch the mixture fit reads, at its sampling resolution (veiled cells lie
outside the fitting disk, hatched cells are invalid); (b) the patch samples, the near component $d_1$ (rust) and the
far component $d_2$ (blue) of the fit, and the read the unimodal factor uses (dashed); {ref}; (c) both hypotheses
back-projected along the source ray (dashed) and projected into the second view (circle $d_1$, diamond $d_2$),
{rec['separation_px']:.0f}\,px apart, against the measured match (cross). The max-mixture factor ends on ${act}$.}}

\caption{{(a) Factors around landmark $\ell_j$ in the last global bundle adjustment: reprojection factors (filled
dots), depth factors (open dots), the example's max-mixture depth factor $\phi^d_{{{i}j}}$ (purple double ring) and its
per-image log-scale $s_{{{i}}}$, held fixed during bundle adjustment and re-estimated between rounds. (b) Cost of this
one observation against the landmark depth in $C_{{{i}}}$: unimodal factor (dashed) and max-mixture factor coloured by
the active component ($d_1$ rust, $d_2$ blue). At the switch the cost jumps by the difference of the normalisers,
which only select the component. The final estimate{fin} uses ${act}$.}}
"""
    (out / "captions.tex").write_text(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rec = json.loads((args.bundle / "record.json").read_text())
    arr = np.load(args.bundle / "arrays.npz")
    scene = np.load(args.scene / "scene.npz")
    info = json.loads((args.scene / "scene.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    fig_pipeline(rec, arr, scene, info, args.out)
    fig_factor(rec, args.out)
    captions(rec, args.out)
    shutil.copy(args.bundle / "record.json", args.out / "record.json")


if __name__ == "__main__":
    main()
