"""paper/icml/make_fig_emergence.py: core size and persistence gap during training, at four thresholds.
Draws emergence.pdf from the saved tables of the 27 main-run models. No model is loaded."""
import os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/home/claude/self-modelling-llm-cml" if "__file__" not in globals() else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = globals().get("OUT", "."); PNG = globals().get("PNG", None)
W = 3.25                                   # one ICML column in inches

P = pd.read_csv(os.path.join(R, "paper", "figs", "pers_cache.csv")); P["gap"] = P["self"] - P["task"]
P["kind"] = np.where(P.family.str.endswith("only"), "one", "three")
S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, "analysis", "v19", "sizes", "*", "sizes.csv"))])
S = S[S.self_def == "all the model's languages"].copy(); S["pct"] = 100 * S.n_self / S.n_alive
S["kind"] = np.where(S.family.str.endswith("only"), "one", "three")
size20 = S.groupby(["kind", "run", "phase"]).pct.mean().groupby(["kind", "phase"]).mean()          # threshold 0.20, phases 0 to 30
g = P.groupby(["kind", "tau", "model", "phase"])[["gap", "self_pct"]].mean().groupby(["kind", "tau", "phase"]).mean()
print("core size at threshold 0.20, phase 0 / 1 / 30: one language %.1f / %.1f / %.1f, three languages %.1f / %.1f / %.1f" % (
    size20["one"][0], size20["one"][1], size20["one"][30], size20["three"][0], size20["three"][1], size20["three"][30]))
print("persistence gap at phase 30 by threshold, three languages:", {t: round(float(g.loc[("three", t, 30), "gap"]), 3) for t in (0.15, 0.2, 0.25, 0.3)})
print("persistence gap at phase 30 by threshold, one language:", {t: round(float(g.loc[("one", t, 30), "gap"]), 3) for t in (0.15, 0.2, 0.25, 0.3)})

TAUS = [0.15, 0.20, 0.25, 0.30]
COL = dict(zip(TAUS, ["#5a9bd4", "#2f78b7", "#12548f", "#062f5c"])); MK = dict(zip(TAUS, ["v", "o", "s", "^"]))
LS = {"three": "-", "one": (0, (4, 2))}
fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.0), sharex=True, gridspec_kw=dict(left=0.185, right=0.80, top=0.89, bottom=0.125, hspace=0.30))
for kind in ("three", "one"):
    for t in TAUS:
        if t == 0.20:
            s = size20[kind]; x, y = s.index.values, s.values
        else:
            s = g.loc[(kind, t), "self_pct"]; x, y = s.index.values, s.values
        a.plot(x, y, color=COL[t], ls=LS[kind], lw=1.2, marker=MK[t], ms=2.6, markevery=(1, 4))
        s = g.loc[(kind, t), "gap"]
        b.plot(s.index.values, s.values, color=COL[t], ls=LS[kind], lw=1.2, marker=MK[t], ms=2.6, markevery=(1, 4))
for t in TAUS:   # direct labels at the right end of the three-language lines
    yend = size20["three"][30] if t == 0.20 else g.loc[("three", t, 30), "self_pct"]
    a.text(31.2, yend, r"$\tau$ = %.2f" % t, color=COL[t], fontsize=7, va="center", ha="left")
a.annotate("untrained", xy=(0, size20["three"][0]), xytext=(4.5, 99), fontsize=7, color="#333333", va="center",
           arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))
a.set_ylim(0, 104); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("core size (%)")
a.set_title("(a) size of the core", loc="left", pad=3)
b.set_ylim(0, 0.105); b.set_ylabel("persistence gap"); b.set_xlabel("training phase (3 phases = 1 cycle)")
b.set_xlim(-0.8, 30.8); b.set_xticks([0, 6, 12, 18, 24, 30]); b.set_title("(b) persistence, core minus non-core", loc="left", pad=3)
b.text(31.2, 0.076, "three\nlanguages", fontsize=7, va="center", ha="left", color="#222222")
b.text(31.2, 0.021, "one\nlanguage", fontsize=7, va="center", ha="left", color="#222222")
h = [plt.Line2D([], [], color="#333333", ls=LS["three"], lw=1.2, label="three languages in rotation"),
     plt.Line2D([], [], color="#333333", ls=LS["one"], lw=1.2, label="one language")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.14, 1.0), ncol=2, fontsize=7, handlelength=2.2, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1)
if PNG: fig.savefig(os.path.join(PNG, "emergence.png"), dpi=220)
fig.savefig(os.path.join(OUT, "emergence.pdf"), dpi=400)
check_figure(fig, os.path.join(OUT, "emergence.pdf"), final_width_in=W, min_pt=7, bbox_inches=None)
plt.close(fig)
