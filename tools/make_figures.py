# Architecture figures in docs/figures (English labels). Usage: python tools/make_figures.py docs/figures   (matplotlib)
# Coordinates: x 0..100 spans the 6.5-inch text width, equal aspect (1 unit = 0.065 in).
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

GRAY, GRAYE = "#eef0f3", "#8a94a0"
ORANGE, ORANGEE = "#fbe7d6", "#c8692a"
BLUE, BLUEE = "#dde9f7", "#2b67a8"
GREEN, GREENE = "#e3f1e0", "#4a8a3c"
INK, LINE = "#1f2328", "#555555"


def canvas(H):
    fig = plt.figure(figsize=(6.5, 6.5 * H / 100))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def box(ax, x0, y0, x1, y1, text, fc=GRAY, ec=GRAYE, fs=7.5, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=fc, ec=ec, lw=0.9, ls=ls))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.3)


def path(ax, pts, color=LINE, ls="-", lw=0.9, head=True):
    ax.plot([p[0] for p in pts[:-1]] + [pts[-1][0]], [p[1] for p in pts[:-1]] + [pts[-1][1]], color=color, lw=lw, ls=ls,
            solid_joinstyle="miter")
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))


def save(fig, name):
    fig.savefig(OUT / name, dpi=300); plt.close(fig)


def legend(ax, x, y, items):
    for fc, ec, t, w in items:
        ax.add_patch(FancyBboxPatch((x, y - 0.9), 2.6, 1.8, boxstyle="round,pad=0,rounding_size=0.3", fc=fc, ec=ec, lw=0.9))
        ax.text(x + 3.4, y, t, va="center", fontsize=7, color=INK)
        x += w


# ------------------------------------------------------------------ Fig. 1 overview
def overview():
    fig, ax = canvas(50)
    legend(ax, 1, 48, [(GRAY, GRAYE, "KAIST / shared", 18), (ORANGE, ORANGEE, "Modification 1 (input side)", 27),
                          (BLUE, BLUEE, "Modification 2 (re-ranker)", 27)])
    box(ax, 1, 36, 12, 44, "Long audio\n(1–5 min)")
    box(ax, 15, 36, 34, 44, "M2D-CLAP audio vectors\n1 s window, 1 s hop")
    box(ax, 15, 23, 34, 31, "M2D-CLAP audio vectors\n1 s window, 0.5 s hop\n(windows overlap)", ORANGE, ORANGEE)
    box(ax, 37, 36, 55, 44, "KAIST System 3\n(frozen)", bold=True)
    box(ax, 37, 23, 55, 31, "Overlapping-window\ndetector (ours)", ORANGE, ORANGEE, bold=True)
    box(ax, 37, 10, 55, 18, "KAIST-recipe\ndetector (ours)\nmemory only")
    box(ax, 59, 23, 73, 44, "Candidate pool\n\n10 refined spans\n~4 salience spans\n10 spans (ours)\n\n≈24.4 per query")
    box(ax, 59, 8, 73, 19, "Encoder memory\n256-d per second\n4 cross-fitted\nversions each", GREEN, GREENE, ls="--")
    box(ax, 77, 24, 91, 38, "Re-ranker\n(ours)\n\none score per\ncandidate", BLUE, BLUEE, bold=False, fs=7.8)
    box(ax, 77, 41, 91, 47, "Top-10 spans", fs=7.8)
    box(ax, 77, 8, 91, 18, "2 s M2D-CLAP ×\ntext cosine:\n6 numbers", BLUE, BLUEE, fs=7.2)
    box(ax, 1, 1.5, 12, 8.5, "Text query")
    # audio
    path(ax, [(12, 40), (15, 40)]); path(ax, [(13.4, 40), (13.4, 27), (15, 27)])
    path(ax, [(34, 40), (37, 40)])
    path(ax, [(35.4, 40), (35.4, 14), (37, 14)])
    ax.plot([35.4, 35.4], [26.4, 27.6], color="white", lw=3, zorder=2)
    ax.plot([34, 37], [27, 27], color=LINE, lw=0.9, zorder=3); path(ax, [(36, 27), (37, 27)])
    # candidates
    path(ax, [(55, 41.5), (59, 41.5)]); path(ax, [(55, 38.5), (59, 38.5)]); path(ax, [(55, 27), (59, 27)])
    ax.text(57, 42.6, "10", fontsize=6.3, ha="center", color="#444"); ax.text(57, 36.6, "~4", fontsize=6.3, ha="center", color="#444")
    ax.text(57, 28.1, "10", fontsize=6.3, ha="center", color="#444")
    path(ax, [(73, 33.5), (77, 33.5)]); path(ax, [(84, 38), (84, 41)])
    # memory
    path(ax, [(55, 24.5), (57, 24.5), (57, 16.5), (59, 16.5)], color=GREENE, ls="--")
    path(ax, [(55, 12.5), (59, 12.5)], color=GREENE, ls="--")
    path(ax, [(73, 13.5), (75, 13.5), (75, 27), (77, 27)], color=GREENE, ls="--")
    path(ax, [(84, 18), (84, 24)], color=BLUEE)
    # text
    path(ax, [(12, 5), (94, 5), (94, 31), (91, 31)], color="#777")
    path(ax, [(84, 5), (84, 8)], color="#777")
    ax.text(13, 3.2, "the text also goes to every detector", fontsize=6.5, color="#666")
    save(fig, "fig1_overview.png")


# ------------------------------------------------------------------ Fig. 2 160 ms branch
def branch():
    fig, ax = canvas(44)
    box(ax, 1, 33, 13, 41, "1 s window $t$\n(audio)")
    box(ax, 16, 33, 35, 41, "M2D-CLAP encoder\ntokens: 7 time columns\n× frequency")
    box(ax, 38, 33, 56, 41, "mean over frequency\n+ CLAP projection\n+ L2 normalisation")
    for j in range(7):
        box(ax, 59 + j * 2.6, 33.5, 61.2 + j * 2.6, 40.5, "", ORANGE, ORANGEE)
    ax.text(77.8, 37, r"$f_{t,1},\dots,f_{t,7}$" + "\n≈160 ms each\n768-d", fontsize=7.3, va="center", color=INK)
    path(ax, [(13, 37), (16, 37)]); path(ax, [(35, 37), (38, 37)]); path(ax, [(56, 37), (59, 37)])
    box(ax, 1, 22, 15, 28, "text vector $q$")
    box(ax, 1, 10, 15, 17, "window vector $c_t$\n(1 s, 768-d)")
    box(ax, 22, 10, 44, 20, "gate for each column\n" + r"$w_{t,j}=\sigma(\mathrm{MLP}([f_{t,j};\,c_t;\,q]))$", ORANGE, ORANGEE)
    box(ax, 48, 10, 70, 20, r"value: $v_{t,j}=W_v f_{t,j}+p_j$" + "\n" + r"$g_t=\mathrm{mean}_{j=1..7}\;w_{t,j}\,v_{t,j}$", ORANGE, ORANGEE)
    box(ax, 73, 11, 82, 19, "$W_p\\,g_t$\n$W_p$ starts\nat zero", ORANGE, ORANGEE, fs=7)
    ax.add_patch(Circle((85.5, 15), 1.5, fc="white", ec=LINE, lw=0.9)); ax.text(85.5, 15, "+", ha="center", va="center", fontsize=9)
    box(ax, 89, 10, 99.5, 20, "detector\n(KAIST\nrecipe)", fs=7.3)
    path(ax, [(68.8, 33.5), (68.8, 24), (59, 24), (59, 20)], color=ORANGEE)
    path(ax, [(59, 24), (33, 24), (33, 20)], color=ORANGEE)
    path(ax, [(15, 25), (18.5, 25), (18.5, 18), (22, 18)], color="#777")
    path(ax, [(15, 13.5), (22, 13.5)])
    path(ax, [(44, 15), (48, 15)], color=ORANGEE); path(ax, [(70, 15), (73, 15)], color=ORANGEE)
    path(ax, [(82, 15), (84, 15)], color=ORANGEE); path(ax, [(87, 15), (89, 15)])
    ax.text(88, 16.4, r"$\tilde c_t$", fontsize=8, ha="center", color=INK)
    path(ax, [(8, 10), (8, 4.5), (85.5, 4.5), (85.5, 13.5)])
    ax.text(46, 2.4, "residual: the window vector is kept, the branch only adds to it", fontsize=6.6, ha="center", color="#666")
    save(fig, "fig2_branch.png")


# ------------------------------------------------------------------ Fig. 3 re-ranker
def reranker():
    fig, ax = canvas(62)
    ax.text(0.5, 59.5, "(a) What one candidate [$s$, $e$] reads from a per-second memory sequence   ($w$ = 2 s, $R$ = 10 s)",
            fontsize=7.8, color=INK, fontweight="bold")
    y0 = 46
    ax.plot([1, 99], [y0, y0], color="#999", lw=0.7)
    for k in range(2, 99, 2):
        ax.plot([k, k], [y0 - 0.45, y0 + 0.45], color="#bbb", lw=0.5)
    s, e, w, R = 40.0, 58.0, 4.0, 20.0        # 2 units per second
    spans = [(s - w - R, s - w, GRAY, GRAYE, 4, 48.2), (s - w, s + w, GREEN, GREENE, 4, 50.6), (s, e, BLUE, BLUEE, 8, 48.2),
             (e - w, e + w, GREEN, GREENE, 4, 50.6), (e + w, e + w + R, GRAY, GRAYE, 4, 48.2)]
    for a, b, fc, ec, n, yy in spans:
        ax.add_patch(FancyBboxPatch((a, yy), b - a, 1.8, boxstyle="round,pad=0,rounding_size=0.3", fc=fc, ec=ec, lw=0.9))
        for i in range(n):
            ax.plot(a + (i + .5) * (b - a) / n, y0, "o", ms=2.3, color=ec, zorder=3)
    ax.text(s - w - R / 2, 42.4, "outside: 4 points", ha="center", fontsize=6.8, color=INK)
    ax.text((s + e) / 2, 42.4, "inside: 8 points", ha="center", fontsize=6.8, color=INK)
    ax.text(e + w + R / 2, 42.4, "outside: 4 points", ha="center", fontsize=6.8, color=INK)
    ax.text(s - w, 53.4, "left edge: 4 points", ha="center", fontsize=6.8, color=INK)
    ax.text(e + w, 53.4, "right edge: 4 points", ha="center", fontsize=6.8, color=INK)
    for x, t in [(s, "$s$"), (e, "$e$")]:
        ax.plot([x, x], [y0 - 1.2, y0 + 3.6], color=INK, lw=0.9); ax.text(x, y0 - 3.4, t, ha="center", fontsize=8)
    ax.text(99, y0 - 2.6, "time", fontsize=6.5, color="#666", ha="right")
    ax.text(0.5, 37.6, "Each point is read by linear interpolation between seconds; a segment's points are averaged into one 256-d "
            "vector.\nRead from 2 detector memories → 8 vectors per candidate.", fontsize=6.8, color="#444", va="center", linespacing=1.3)
    ax.text(0.5, 31.2, "(b) Scoring network (width $d$ = 128, one layer)", fontsize=7.8, color=INK, fontweight="bold")
    yb0, yb1 = 16, 28
    xs = [(0.5, 14.5), (17, 30.5), (33, 47), (49.5, 66), (68.5, 82), (84.5, 99.5)]
    texts = ["8 segment\nvectors $v_{i,1..8}$\n(2 memories × 4)", "Linear + LN\n+ segment-type\nembedding",
             "cross-attention\nto text tokens\n(4 heads) + FFN", "concatenate 8\n+ 5 box numbers $u_i$\n+ 6 similarity $\\phi_i$\n→ MLP",
             "+ source\nembedding\n(refined / salience\n/ our detector)", "self-attention\nacross all\ncandidates of\nthe query"]
    for i, ((a, b), t) in enumerate(zip(xs, texts)):
        box(ax, a, yb0, b, yb1, t, *(() if i == 0 else (BLUE, BLUEE)), fs=7)
    for (a, b), (c, d) in zip(xs[:-1], xs[1:]):
        path(ax, [(b, (yb0 + yb1) / 2), (c, (yb0 + yb1) / 2)])
    box(ax, 33, 2, 47, 10, "text tokens\n(M2D-CLAP)", fs=7)
    box(ax, 86, 2, 99.5, 10, "Linear → score $z_i$", BLUE, BLUEE, fs=7)
    box(ax, 49.5, 1, 83.5, 11, "train: cross-entropy of $\\sigma(z_i)$ against $y_i$ (best IoU)\n"
        "test: average $z_i$ over the 4 memory versions,\nsort, drop exact duplicates, keep the top 10", fs=6.8, ls="--")
    path(ax, [(40, 10), (40, yb0)]); path(ax, [(92, yb0), (92, 10)]); path(ax, [(86, 6), (83.5, 6)])
    save(fig, "fig3_reranker.png")


overview(); branch(); reranker()
print("ok")
