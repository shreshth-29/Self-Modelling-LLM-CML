"""paper/icml/make_figs_icml.py (same as paper/make_figs.py with the ICML terms: core / non-core)
: figures and small tables for the end-of-semester paper. Reads only the result tables in analysis/."""
import glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); A = lambda *p: os.path.join(R, "analysis", *p)
OUT = os.path.join(R, "paper", "icml", "figs")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
                     "font.family": "serif"})
SELF, TASK, GREY = "#1f5fa8", "#d9822b", "#8a8a8a"
HI, ES = "#1f5fa8", "#c2452d"
NAME = {"hi_only": "Hi", "hi_same": "Hi,Mr,Ne", "hi_indic": "Hi,Gu,Pa", "hi_distant": "Hi,Zh,Ar", "es_only": "Es",
        "es_close": "Es,Pt,It", "es_romance": "Es,Fr,Ro", "es_europe": "Es,De,Ru", "es_distant": "Es,Zh,Ar"}
ORDER = list(NAME)
run = pd.read_csv(A("v19", "summary", "per_run.csv"))

# ---------------------------------------------------------------- persistence (v19): per phase and per threshold
cache = os.path.join(R, "paper", "figs", "pers_cache.csv")
if not os.path.exists(cache):
    rows = []
    for f in sorted(glob.glob(A("v19", "persistence", "*", "pers_p*.csv.gz"))):
        d = pd.read_csv(f); d = d[(d.alive == 1) & (d.valid == 1)]
        for col, tau in [("in_self_15", 0.15), ("in_self", 0.20), ("in_self_25", 0.25), ("in_self_30", 0.30)]:
            g = d.groupby(["layer", col]).persistence.mean().unstack()
            n = d.groupby(["layer", col]).size().unstack()
            ok = (n.get(1, 0) >= 20) & (n.get(0, 0) >= 20)
            if 1 not in g or 0 not in g or ok.sum() == 0: continue
            rows.append({"model": d.model.iloc[0], "family": d.family.iloc[0], "phase": int(d.phase_b.iloc[0]), "tau": tau,
                         "self": g[1][ok].mean(), "task": g[0][ok].mean(), "layers": int(ok.sum()),
                         "self_pct": 100 * (n[1][ok] / (n[1][ok] + n[0][ok])).mean()})
    pd.DataFrame(rows).to_csv(cache, index=False)
P = pd.read_csv(cache); P["gap"] = P["self"] - P["task"]

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw={"width_ratios": [1.15, 1]})
p2 = P[P.tau == 0.20]; m = p2.groupby(["family", "model"])[["self", "task"]].mean().reset_index()
for i, f in enumerate(ORDER):
    y = len(ORDER) - 1 - i + (0.5 if f.startswith("hi") else 0); s = m[m.family == f]
    ax[0].plot([s.task.mean(), s.self.mean()], [y, y], color="#bbbbbb", lw=1.5, zorder=1)
    ax[0].scatter(s.task, [y] * len(s), color=TASK, s=14, zorder=2, label="non-core neurons" if i == 0 else None)
    ax[0].scatter(s.self, [y] * len(s), color=SELF, s=14, zorder=2, label="core neurons" if i == 0 else None)
ax[0].set_yticks([len(ORDER) - 1 - i + (0.5 if f.startswith("hi") else 0) for i, f in enumerate(ORDER)]); ax[0].set_yticklabels([NAME[f] for f in ORDER])
ax[0].set_xlabel("persistence between consecutive phases"); ax[0].legend(loc="upper center", bbox_to_anchor=(0.62, 0.62), fontsize=7, handletextpad=0.2)
ax[0].set_title("(a) average persistence, one dot per seed", fontsize=8, loc="left")
g = p2.groupby(["family", "phase"]).gap.mean().reset_index()
for f in ORDER:
    s = g[g.family == f]; one = f.endswith("only")
    ax[1].plot(s.phase, s.gap, color=GREY if one else (HI if f.startswith("hi") else ES), lw=1.0 if one else 1.2, ls="--" if one else "-", alpha=0.9)
ax[1].plot([], [], color=HI, label="Hindi sets (3 languages)"); ax[1].plot([], [], color=ES, label="Spanish sets (3 languages)")
ax[1].plot([], [], color=GREY, ls="--", label="one language"); ax[1].legend(fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.42))
ax[1].set_xlabel("phase"); ax[1].set_ylabel("persistence, core minus non-core"); ax[1].set_ylim(0, None)
ax[1].set_title("(b) the gap over training", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/persistence.pdf"); plt.close(fig)

# ---------------------------------------------------------------- threshold: group size (v13) and persistence gap (v19)
sw = pd.read_csv(A("v13", "defn", "sweep.csv")); sw = sw[sw.measure == "corr"]; sw["pct"] = 100 * sw.largest / 2560
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
u = sw[sw.kind.isin(["init", "fresh"])].groupby("tau").pct.mean(); t = sw[sw.kind == "trained"].groupby("tau").pct.mean()
ax[0].plot(u.index, u.values, color=GREY, ls="--", marker="o", ms=2.5, label="untrained models"); ax[0].plot(t.index, t.values, color=SELF, marker="o", ms=2.5, label="trained models")
ax[0].axvline(0.2, color="k", lw=0.5, ls=":"); ax[0].set_xlim(0.04, 0.62); ax[0].set_xlabel(r"threshold $\tau$ on $|$correlation$|$"); ax[0].set_ylabel("largest group (% of layer)")
ax[0].legend(fontsize=7); ax[0].set_title("(a) size of the largest group", fontsize=8, loc="left")
P["kind"] = np.where(P.family.str.endswith("only"), "one language", "three languages")
tg = P.groupby(["kind", "model", "tau"]).gap.mean().groupby(["kind", "tau"]).agg(["mean", "std"]).reset_index()
for k, c, ls in [("three languages", SELF, "-"), ("one language", GREY, "--")]:
    s = tg[tg.kind == k]; ax[1].errorbar(s.tau, s["mean"], yerr=s["std"], color=c, ls=ls, marker="o", ms=3, capsize=2, lw=1.2, label=k)
ax[1].set_xticks([0.15, 0.2, 0.25, 0.3]); ax[1].set_ylim(0, None); ax[1].set_xlabel(r"threshold $\tau$"); ax[1].set_ylabel("persistence, core minus non-core")
ax[1].legend(fontsize=7); ax[1].set_title("(b) persistence gap, 27 runs", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/threshold.pdf"); plt.close(fig)
tt = P.groupby(["family", "model", "tau"])[["gap", "self_pct"]].mean().groupby(["family", "tau"]).mean().unstack("tau").loc[ORDER]
tt.round(3).to_csv(f"{OUT}/threshold_table.csv"); print(tt.round(3).to_string())

# ---------------------------------------------------------------- recovery curves (v16), trial A
c = pd.read_csv(A("v16", "summary", "curves.csv")); c = c[(c.trial == "A") & (c["size"].isin(["strong", "both"])) & (c.metric == "val_loss") & (c.step > 0)]
fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.85), sharey=True)
for a, (f, title) in zip(ax, [("hindi", "Hindi only"), ("related", "Hindi, Gujarati, Punjabi"), ("distant", "Hindi, Chinese, Arabic")]):
    b = c[(c.family == f) & (c.group == "none")].set_index("step").value
    for gname, col in [("self", SELF), ("task", TASK)]:
        s = c[(c.family == f) & (c.group == gname)].set_index("step")
        a.plot(s.index, 100 * s["diff"] / b.loc[s.index], color=col, marker="o", ms=2.5, lw=1.2, label={"self": "core", "task": "non-core"}[gname] + " neurons reset")
        a.fill_between(s.index, 100 * s.d25 / b.loc[s.index], 100 * s.d75 / b.loc[s.index], color=col, alpha=0.15, lw=0)
    a.axhline(0, color="k", lw=0.5); a.set_xscale("log"); a.set_title(title, fontsize=8); a.set_xlabel("training steps on Indonesian")
ax[0].set_ylabel("loss above baseline (%)"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/recovery.pdf"); plt.close(fig)

# ---------------------------------------------------------------- relatedness (v19)
fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.2), sharey="col")
Y = [("unseen_avg", "core minus non-core (%)"), ("forgetting", "core minus non-core (%)"), ("ratio", "core cost / non-core cost")]
T = ["(a) new language", "(b) forgetting", "(c) new language, ratio"]
run["ratio"] = run.unseen_avg_self / run.unseen_avg_task
for r, (xc, xl) in enumerate([("token_distance", "token distance"), ("genetic", "URIEL genetic distance")]):
    for k, (yc, yl) in enumerate(Y):
        a = ax[r, k]
        for lad, col, mk in [("hindi", HI, "o"), ("romance", ES, "s")]:
            s = run[(run.ladder == lad)]; one = s[s.family.str.endswith("only")]; many = s[~s.family.str.endswith("only")]
            a.scatter(many[xc], many[yc], color=col, marker=mk, s=12, alpha=0.85, label={"hindi": "Hindi sets", "romance": "Spanish sets"}[lad])
            mm = many.groupby("family")[[xc, yc]].mean().sort_values(xc); a.plot(mm[xc], mm[yc], color=col, lw=0.8, alpha=0.6)
            if yc != "forgetting" and len(one): a.axhline(one[yc].mean(), color=col, lw=1.0, ls=(0, (4, 2)))
        a.set_xlabel(xl); a.set_ylabel(yl, fontsize=7.5)
        if r == 0: a.set_title(T[k], fontsize=8, loc="left")
ax[0, 1].legend(fontsize=7, loc="lower right"); ax[0, 0].set_ylim(0, None); ax[0, 1].set_ylim(0, None)
fig.text(0.01, 0.005, "Dashed lines: the one-language run of the same colour (no forgetting test there). One point per run.", fontsize=6.5)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{OUT}/relatedness.pdf"); plt.close(fig)

fam = run.groupby("family")[["unseen_avg_self", "unseen_avg_task", "unseen_avg", "ratio", "next_end", "forgetting", "static_shuffle_self", "static_shuffle_task",
                             "persistence_self", "persistence_task", "self_size_pct", "token_distance", "genetic", "featural"]].mean().loc[ORDER]
fam.round(3).to_csv(f"{OUT}/v19_table.csv"); print(fam.round(2).to_string())
print(run.groupby("family").ratio.agg(["mean", "std"]).loc[ORDER].round(2))
from scipy.stats import spearmanr
m3 = run[~run.family.str.endswith("only")]
for lad in ["hindi", "romance"]:
    s = m3[m3.ladder == lad]; print(lad, "ratio vs token", spearmanr(s.token_distance, s.ratio), "vs genetic", spearmanr(s.genetic, s.ratio))
