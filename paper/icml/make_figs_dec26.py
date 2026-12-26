"""paper/icml/make_figs_dec26.py: figures changed after Adi's comments of 23 Dec 2026.
Draws persistence.pdf, corr_matrix.pdf, lesion.pdf and relatedness.pdf from the saved result tables in analysis/.
Run from any folder. OUT is the folder the PDFs are written to (default: the current folder)."""
import os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/home/claude/self-modelling-llm-cml" if "__file__" not in globals() else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = lambda *p: os.path.join(R, "analysis", *p)
OUT = globals().get("OUT", ".")
PNG = globals().get("PNG", None)          # optional folder for check PNGs
W = 6.75                                   # ICML text width in inches

CORE, NON = "#1f5fa8", "#d9822b"
C_ONE, C_HI, C_ES, C_DIV = "#6b6b6b", "#1b7f79", "#b23a2a", "#5b2a86"
NAME = {"hi_only": "Hi", "es_only": "Es", "hi_same": "Hi,Mr,Ne", "hi_indic": "Hi,Gu,Pa", "es_close": "Es,Pt,It",
        "es_romance": "Es,Fr,Ro", "es_europe": "Es,De,Ru", "hi_distant": "Hi,Zh,Ar", "es_distant": "Es,Zh,Ar"}
GROUPS = [("one language", ["hi_only", "es_only"], C_ONE), ("Hindi sets", ["hi_same", "hi_indic"], C_HI),
          ("Spanish sets", ["es_close", "es_romance", "es_europe"], C_ES), ("diverse sets", ["hi_distant", "es_distant"], C_DIV)]
GCOL = {f: c for _, fs, c in GROUPS for f in fs}
GMK = {"one language": "D", "Hindi sets": "o", "Spanish sets": "s", "diverse sets": "^"}
FMK = {f: GMK[g] for g, fs, _ in GROUPS for f in fs}
GLS = {"one language": (0, (4, 2)), "Hindi sets": "-", "Spanish sets": "-", "diverse sets": (0, (1, 1))}
FLS = {f: GLS[g] for g, fs, _ in GROUPS for f in fs}


def rows_y():
    """y position of every set in the dot plots, with a gap between groups."""
    y, pos, heads = 0.0, {}, []
    for g, fs, c in GROUPS:
        heads.append((g, y, c))
        for f in fs:
            pos[f] = y; y += 1
        y += 0.55
    return pos, heads, y - 0.55


def save(fig, name):
    if PNG: fig.savefig(os.path.join(PNG, name.replace(".pdf", ".png")), dpi=200)
    fig.savefig(os.path.join(OUT, name), dpi=400)
    check_figure(fig, os.path.join(OUT, name), final_width_in=W, min_pt=7, bbox_inches=None)
    plt.close(fig)


run = pd.read_csv(A("v19", "summary", "per_run.csv"))
run["ratio"] = run.unseen_avg_self / run.unseen_avg_task
P = pd.read_csv(os.path.join(R, "paper", "figs", "pers_cache.csv")); P = P[P.tau == 0.20].copy(); P["gap"] = P["self"] - P["task"]

# ------------------------------------------------------------------ Figure 1: persistence
pos, heads, ymax = rows_y()
fig = plt.figure(figsize=(W, 2.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], left=0.125, right=0.985, top=0.75, bottom=0.165, wspace=0.50)
ax = fig.add_subplot(gs[0, 0])
m = P.groupby(["family", "model"])[["self", "task"]].mean().reset_index()
size = run.groupby("family").self_size_pct.mean()
for f, y in pos.items():
    s = m[m.family == f]
    ax.plot([s.task.mean(), s.self.mean()], [y, y], color="#bdbdbd", lw=1.4, zorder=1)
    ax.scatter(s.task, [y] * len(s), color=NON, marker="s", s=13, zorder=2, label="non-core neurons" if f == "hi_only" else None)
    ax.scatter(s.self, [y] * len(s), color=CORE, marker="o", s=13, zorder=3, label="core neurons" if f == "hi_only" else None)
    ax.text(1.03, y, f"{size[f]:.0f}%", ha="left", va="center", fontsize=7, color="#333333", transform=ax.get_yaxis_transform())
ax.text(1.03, -1.55, "core\nsize", ha="left", va="center", fontsize=7, color="#333333", transform=ax.get_yaxis_transform())
ax.set_yticks(list(pos.values())); ax.set_yticklabels([NAME[f] for f in pos]); ax.set_ylim(ymax + 0.5, -2.1)
for t, f in zip(ax.get_yticklabels(), pos): t.set_color(GCOL[f])
ax.set_xlim(0.44, 1.0); ax.set_xlabel("persistence between consecutive phases")
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.03), ncol=2, fontsize=7, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)
ax.set_title("(a) average persistence, one dot per seed", loc="left", pad=30)

ax = fig.add_subplot(gs[0, 1])
g = P.groupby(["family", "phase"]).gap.mean().reset_index()
for f in pos:
    s = g[g.family == f]
    ax.plot(s.phase, s.gap, color=GCOL[f], lw=1.1, ls=FLS[f], marker=FMK[f], ms=2.2, markevery=3, alpha=0.95)
for gname, fs, c in GROUPS:
    ax.plot([], [], color=c, ls=GLS[gname], marker=GMK[gname], ms=3, lw=1.1, label=gname)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.03), ncol=2, fontsize=7, handlelength=1.9, handletextpad=0.3, columnspacing=0.9, borderaxespad=0, labelspacing=0.2)
ax.set_xlim(0, 30.5); ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]); ax.set_ylim(0, 0.105)
ax.set_xlabel("training phase (3 phases = 1 cycle)"); ax.set_ylabel("persistence, core minus non-core")
ax.set_title("(b) persistence gap at every phase", loc="left", pad=30)
save(fig, "persistence.pdf")

# ------------------------------------------------------------------ Figure 2: correlation matrices, one language against continual
M = A("v11", "matrix"); PN = pd.read_csv(os.path.join(M, "persistence_per_neuron.csv"))
PC, PNN, PC_T, PN_T, BOX = "#7A3FB0", "#D08A3C", "#5B2A86", "#8A4F00", "#5FD3A0"
PAN = [("hindi", "enc2", "(a) one language: Hindi"), ("distant", "enc2", "(b) continual: Hindi, Chinese, Arabic")]
fig = plt.figure(figsize=(W, 2.5))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 0.36], width_ratios=[1, 0.035, 0.42, 1, 0.035], hspace=0.1, wspace=0.05, left=0.085, right=0.925, top=0.92, bottom=0.16)
corr_stats = []
for c, (mname, L, title) in enumerate(PAN):
    col = 0 if c == 0 else 3
    Rm = np.load(os.path.join(M, f"R_{mname}_{L}.npy")).astype(np.float32); off = ~np.eye(Rm.shape[0], dtype=bool)
    vmax = float(np.percentile(Rm[off], 99.5))
    d = PN[(PN.model == mname) & (PN.layer == L)].sort_values("position")
    ns = int(d.in_self.sum()); ok = d.valid.values.astype(bool); isf = d.in_self.values.astype(bool); x = d.position.values; y = d.persistence.values
    ax = fig.add_subplot(gs[0, col])
    im = ax.imshow(Rm, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest", extent=(0, 2560, 2560, 0), aspect="auto", rasterized=True)
    ax.plot([10, ns, ns, 10, 10], [10, 10, ns, ns, 10], color=BOX, lw=1.2)
    ax.text(ns + 50, ns / 2, f"core\n{ns} neurons", ha="left", va="center", fontsize=7, color="white", fontweight="bold")
    set_frame(ax, "boxed"); ax.set_xlim(0, 2560); ax.set_ylim(2560, 0); ax.set_xticks([]); ax.set_yticks([0, 1000, 2000])
    ax.set_title(title, loc="left", pad=3)
    if c == 0: ax.set_ylabel("neuron (reordered)")
    cax = fig.add_subplot(gs[0, col + 1])
    cb = fig.colorbar(im, cax=cax, extend="max"); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.5)
    cb.set_ticks([0, 0.01, 0.02, 0.03] if vmax < 0.04 else [0, 0.02, 0.04]); cb.set_label("mean |correlation|", fontsize=7, labelpad=3)
    a2 = fig.add_subplot(gs[1, col])
    a2.scatter(x[ok & isf], y[ok & isf], s=0.8, color=PC, alpha=0.6, linewidths=0, rasterized=True)
    a2.scatter(x[ok & ~isf], y[ok & ~isf], s=0.8, color=PNN, alpha=0.6, linewidths=0, marker="s", rasterized=True)
    mc, mn = y[ok & isf].mean(), y[ok & ~isf].mean(); corr_stats.append((mname, L, ns, round(float(mc), 3), round(float(mn), 3), round(vmax, 4)))
    a2.plot([0, ns], [mc, mc], color="black", lw=1.2); a2.plot([ns, 2560], [mn, mn], color="black", lw=1.2)
    a2.set_xlim(0, 2560); a2.set_ylim(-0.08, 1.38); a2.set_xticks([0, 500, 1000, 1500, 2000, 2500]); a2.set_yticks([0, 0.5, 1])
    a2.text(ns / 2, 1.34, f"core: {mc:.2f}", ha="center", va="top", fontsize=7, color=PC_T, fontweight="bold")
    a2.text((ns + 2560) / 2, 1.34, f"non-core: {mn:.2f}", ha="center", va="top", fontsize=7, color=PN_T, fontweight="bold")
    if c == 0: a2.set_ylabel("persistence")
    a2.set_xlabel("neuron (same order as above)")
print("corr_matrix panels (model, layer, core size, persistence core, non-core, colour cap):", corr_stats)
save(fig, "corr_matrix.pdf")

# ------------------------------------------------------------------ Figure: lesion cost during the learning of a new language
rows = []
for f in glob.glob(A("v19", "heldout_*", "*", "p*", "curves.csv")):
    d = pd.read_csv(f); lab = f.split(os.sep)[-3]
    b = d[d.cond == "none"].set_index("step").val_loss
    for cond, name in [("self@1.0", "core"), ("task@1.0", "non")]:
        s = d[d.cond == cond].set_index("step").val_loss
        rows += [(lab, d.family.iloc[0], name, st, 100 * (s[st] - b[st]) / b[st]) for st in s.index if st >= 100]
Cv = pd.DataFrame(rows, columns=["model", "family", "group", "step", "cost"])
Mv = Cv.groupby(["family", "model", "group", "step"]).cost.mean().reset_index()
ov = Mv.groupby(["group", "step"]).cost.agg(["mean", "std"]); fam_c = Mv.groupby(["family", "group", "step"]).cost.mean()
print("lesion cost by step, mean and sd over 27 models:\n", ov.round(2).to_string())
fig = plt.figure(figsize=(W, 2.1))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.05], left=0.075, right=0.985, top=0.79, bottom=0.21, wspace=0.42)
ax = fig.add_subplot(gs[0, 0])
steps = sorted(Cv.step.unique())
for gname, col, mk, lab in [("core", CORE, "o", "core lesion"), ("non", NON, "s", "non-core lesion")]:
    for f in pos:
        ax.plot(steps, fam_c[f][gname].reindex(steps), color=col, lw=0.6, alpha=0.35)
    ax.plot(steps, ov.loc[gname]["mean"], color=col, marker=mk, ms=3.5, lw=1.8, label=lab)
ax.axhline(0, color="k", lw=0.5)
ax.set_xscale("log"); ax.set_xticks([100, 200, 300, 500, 750, 1000, 1500]); ax.set_xticklabels(["100", "200", "300", "500", "750", "1000", "1500"]); ax.minorticks_off()
ax.set_ylim(0, None); ax.set_xlabel("training steps on the new language after the lesion"); ax.set_ylabel("loss above baseline (%)")
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7, handletextpad=0.4, columnspacing=1.6, borderaxespad=0.2)
ax.set_title("(a) lesion cost during training", loc="left")

ax = fig.add_subplot(gs[0, 1])
for f, y in pos.items():
    s = run[run.family == f]
    ax.plot([s.unseen_avg_task.mean(), s.unseen_avg_self.mean()], [y, y], color="#bdbdbd", lw=1.4, zorder=1)
    ax.scatter(s.unseen_avg_task, [y] * len(s), color=NON, marker="s", s=13, zorder=2)
    ax.scatter(s.unseen_avg_self, [y] * len(s), color=CORE, marker="o", s=13, zorder=3)
ax.set_yticks(list(pos.values())); ax.set_yticklabels([NAME[f] for f in pos]); ax.set_ylim(ymax + 0.6, -0.6)
for t, f in zip(ax.get_yticklabels(), pos): t.set_color(GCOL[f])
ax.set_xlim(0, None); ax.set_xlabel("lesion cost, mean of steps 100 to 1,500 (%)")
ax.set_title("(b) per language set, one dot per seed", loc="left")
save(fig, "lesion.pdf")

# ------------------------------------------------------------------ Figure: importance against distance
u = pd.read_csv(os.path.join(R, "relatedness_uriel_v19.csv"))
code = {"Spanish": "es", "Portuguese": "pt", "Italian": "it", "Chinese": "zh", "Arabic": "ar", "German": "de", "Russian": "ru", "French": "fr",
        "Romanian": "ro", "Hindi": "hi", "Gujarati": "gu", "Punjabi": "pa", "Marathi": "mr", "Nepali": "ne"}
new = {"indonesian": "id", "turkish": "tr", "finnish": "fi", "korean": "ko"}
def dist(a, b, col):
    r = u[((u.lang_a == a) & (u.lang_b == b)) | ((u.lang_a == b) & (u.lang_b == a))]; return float(r[col].iloc[0])
rows = []
for lang, lc in new.items():
    for _, r in run.iterrows():
        langs = [code[x.strip()] for x in r.languages.split(",")]
        rows.append((r.family, lang, np.mean([dist(l, lc, "featural") for l in langs]), r[f"unseen_{lang}"]))
D = pd.DataFrame(rows, columns=["family", "lang", "featural", "diff"]).groupby(["family", "lang"]).mean().reset_index()
from scipy.stats import spearmanr
print("new language to training languages, featural distance against core minus non-core, 36 points: rho=%.2f p=%.3f" % spearmanr(D.featural, D["diff"]))
fig = plt.figure(figsize=(W, 2.0))
gs = fig.add_gridspec(1, 4, left=0.065, right=0.99, top=0.80, bottom=0.30, wspace=0.46)
PANELS = [("unseen_avg", "(a) new language", "core minus non-core (%)"), ("forgetting", "(b) forgetting", "core minus non-core (%)"), ("ratio", "(c) new language, ratio", "core cost / non-core cost")]
many = run[~run.family.str.endswith("only")]
for k, (yc, title, yl) in enumerate(PANELS):
    a = fig.add_subplot(gs[0, k])
    for f in many.family.unique():
        s = many[many.family == f]; a.scatter(s.token_distance, s[yc], color=GCOL[f], marker=FMK[f], s=11, alpha=0.9, linewidths=0)
    for lad, fs in [("hi", ["hi_same", "hi_indic", "hi_distant"]), ("es", ["es_close", "es_romance", "es_europe", "es_distant"])]:
        mm = many[many.family.isin(fs)].groupby("family")[["token_distance", yc]].mean().sort_values("token_distance")
        a.plot(mm.token_distance, mm[yc], color=C_HI if lad == "hi" else C_ES, lw=0.8, alpha=0.7, zorder=0)
        if yc != "forgetting": a.axhline(run[run.family == lad + "_only"][yc].mean(), color=C_HI if lad == "hi" else C_ES, lw=0.9, ls=(0, (4, 2)))
    a.set_xlabel("token distance\n(training languages)"); a.set_ylabel(yl); a.set_title(title, loc="left", pad=4)
    if yc != "ratio": a.set_ylim(0, None)
    a.set_xlim(0.38, 0.98)
a = fig.add_subplot(gs[0, 3])
for f in D.family.unique():
    s = D[D.family == f]; a.scatter(s.featural, s["diff"], color=GCOL[f], marker=FMK[f], s=11, alpha=0.9, linewidths=0)
a.set_ylim(0, None); a.set_xlabel("featural distance\n(new language to set)"); a.set_ylabel("core minus non-core (%)")
a.set_title("(d) by new language", loc="left", pad=4)
h = [plt.Line2D([], [], color=c, marker=GMK[gname], ls="", ms=4, label=gname) for gname, _, c in GROUPS]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=5, fontsize=7, handletextpad=0.2, columnspacing=1.1, borderaxespad=0.2)
save(fig, "relatedness.pdf")
