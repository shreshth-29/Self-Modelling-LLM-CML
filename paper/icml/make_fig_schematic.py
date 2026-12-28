"""paper/icml/make_fig_schematic.py: schematic of the three steps of the diagnostic.
Draws schematic.pdf. The picture is an illustration and uses no measured data."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = globals().get("OUT", "."); PNG = globals().get("PNG", None)
W = 3.25
CORE, NON, BASE = "#1f5fa8", "#d9822b", "#555555"
rng = np.random.default_rng(0)

fig = plt.figure(figsize=(W, 1.7))
gs = fig.add_gridspec(1, 3, left=0.015, right=0.985, top=0.84, bottom=0.25, wspace=0.22, width_ratios=[1, 1.0, 1.05])

# step 1: a correlation matrix with one large block
a = fig.add_subplot(gs[0, 0]); n, k = 24, 11
M = rng.uniform(0.0, 0.25, (n, n)); M[:k, :k] += rng.uniform(0.35, 0.75, (k, k)); M = (M + M.T) / 2; np.fill_diagonal(M, 1)
a.imshow(M, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
a.plot([-0.5, k - 0.5, k - 0.5, -0.5, -0.5], [-0.5, -0.5, k - 0.5, k - 0.5, -0.5], color="#5FD3A0", lw=1.3)
a.text(k + 0.6, k / 2 - 0.5, "core", color="white", fontsize=7, fontweight="bold", va="center")
a.set_xticks([]); a.set_yticks([]); set_frame(a, "boxed")
a.set_title("1. core", loc="left", pad=3); a.set_xlabel("correlation of\nneurons", labelpad=3)

# step 2: the same neurons at two checkpoints
b = fig.add_subplot(gs[0, 1]); m = 8
xs = np.arange(m); iscore = xs < 4
change = np.where(iscore, 0.12, 0.42)
for i in xs:
    c = CORE if iscore[i] else NON
    b.plot([i, i], [1, 0], color=c, lw=0.5 + 2.2 * (1 - change[i] * 2), alpha=0.9, solid_capstyle="round")
    b.scatter([i], [1], s=16, color=c, marker="o" if iscore[i] else "s", zorder=3)
    b.scatter([i], [0], s=16, color=c, marker="o" if iscore[i] else "s", zorder=3)
b.text(1.5, 1.3, "core", fontsize=7, color=CORE, ha="center", fontweight="bold"); b.text(5.5, 1.3, "other", fontsize=7, color="#8A4F00", ha="center", fontweight="bold")
b.set_xlim(-0.8, m - 0.2); b.set_ylim(-0.3, 1.55); b.axis("off")
b.set_title("2. persistence", loc="left", pad=3)
b.text(0.5, -0.06, "same neurons at\nthe next phase", transform=b.transAxes, fontsize=8, ha="center", va="top")

# step 3: learning a new language after a lesion
c = fig.add_subplot(gs[0, 2]); t = np.linspace(0, 1, 60)
base = 0.25 + 0.75 * np.exp(-5 * t)
c.plot(t, base, color=BASE, lw=1.2); c.plot(t, base + 0.10 * np.exp(-1.2 * t) * (1 - np.exp(-30 * t)), color=NON, lw=1.2, ls=(0, (4, 2)))
c.plot(t, base + 0.24 * np.exp(-1.2 * t) * (1 - np.exp(-30 * t)), color=CORE, lw=1.4)
c.text(0.97, 0.86, "core lesion", fontsize=7, color=CORE, fontweight="bold", ha="right"); c.text(0.97, 0.74, "other lesion", fontsize=7, color="#8A4F00", fontweight="bold", ha="right")
c.text(0.97, 0.62, "no lesion", fontsize=7, color=BASE, ha="right")
c.set_xticks([]); c.set_yticks([]); c.set_xlim(0, 1); c.set_ylim(0.1, 1.05)
c.set_ylabel("loss", labelpad=1); c.set_xlabel("steps on a\nnew language", labelpad=3)
c.set_title("3. lesion", loc="left", pad=3)
if PNG: fig.savefig(os.path.join(PNG, "schematic.png"), dpi=220)
fig.savefig(os.path.join(OUT, "schematic.pdf"), dpi=400)
check_figure(fig, os.path.join(OUT, "schematic.pdf"), final_width_in=W, min_pt=7, bbox_inches=None)
plt.close(fig)
