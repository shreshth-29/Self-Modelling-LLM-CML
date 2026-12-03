"""summary_v19.py: the relatedness campaign in one table and a few figures. CPU only; reads analysis/<root>/ (written by exp_v19.py).

  python summary_v19.py                 (--root v19_test --tiny is the test's call: the same code on the tiny results)

QUESTION: does the importance of the self grow as the languages of a run get less related?

Y: candidate importance measures. Every one is "self minus task" with the SAME lesion in every kind of run
   (the same fixed number of neurons per layer, v19_config.FIXED_N), one value per run:
  persistence_gap     persistence score of self neurons minus task neurons (no lesion at all), phases 6 on
  static_shuffle      lesion WITHOUT training, weights shuffled: loss rise on the run's own languages, % of the intact loss
  static_reinit       the same with re-initialised weights
  static_chrf         the same as static_shuffle in chrF points lost
  unseen_avg          lesion, then learn a language no run has seen: extra loss, % of the no-lesion loss, average from step 100 on,
                      averaged over the held-out languages  (THE measure agreed with Adi)   + one column per held-out language
  unseen_end          the same at the last step
  next_end            lesion, then learn the run's next language: extra loss at the last step, %  (one-language runs: the same language again)
  forgetting          lesion, then learn the next language: loss on the language learned just BEFORE, % of the no-lesion value
                      (how much more the old language is forgotten; empty for one-language runs)
X: relatedness of a run's languages = the average distance between its (three) languages; 0 for a one-language run:
  rung                position on the ladder (0 = one language ... unrelated)
  token_distance      measured on our own data with our tokenizer (what the model sees): Jensen-Shannon divergence of piece frequencies
  genetic, syntactic, phonological, inventory, featural, geographic      URIEL (lang2vec feature vectors, cosine distance)

Writes analysis/<root>/summary/: per_run.csv, per_family.csv, trend.csv, report.txt, importance_vs_relatedness.png (every Y against
the main X measures), ladder.png (the agreed measure along the two ladders), training.png (chrF and self size per kind of run).
"""
import os, glob, json, argparse, itertools, warnings
import numpy as np, pandas as pd
import v19_config as CFG
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(); ap.add_argument("--root", default=CFG.OUTROOT); ap.add_argument("--tiny", action="store_true"); args = ap.parse_args()
A = os.path.join(CFG.REPO, "analysis", args.root); OUT = os.path.join(A, "summary"); os.makedirs(OUT, exist_ok=True)
FIRST = 3 if args.tiny else CFG.HEADLINE_FROM[0]
fam_of = lambda label: label.rsplit("_", 1)[0]
LAD_COL = {"hindi": "#C8102E", "romance": "#2A6F97"}
LAD_NAME = {"hindi": "Hindi ladder", "romance": "Romance ladder"}

def last_used():
    """label -> last checkpoint before the run lost plasticity (from exp_v19's table); missing = all"""
    out = {}
    for f in glob.glob(f"{A}/plasticity*.csv"):
        d = pd.read_csv(f)
        out.update(dict(zip(d["label"], d["last_checkpoint_used"])))
    return out
LAST = last_used()
ok_phase = lambda label, ph: ph <= LAST.get(label, 10 ** 9)

# ------------------------------------------------------------------ X: relatedness of every kind of run
def pair_table(path, cols):
    if not os.path.exists(path):
        return {}
    d = pd.read_csv(path); out = {}
    for _, r in d.iterrows():
        for c in cols:
            if c in d.columns:
                out[(r["lang_a"], r["lang_b"], c)] = out[(r["lang_b"], r["lang_a"], c)] = float(r[c])
    return out
URIEL = ["genetic", "syntactic", "phonological", "inventory", "featural", "geographic"]
PAIRS = {**pair_table(os.path.join(CFG.REPO, "relatedness_uriel_v19.csv"), URIEL),
         **pair_table(os.path.join(CFG.REPO, "analysis", CFG.OUTROOT, "token_overlap.csv"), ["token_distance"])}
XS = ["rung", "token_distance"] + URIEL
def x_of(fam):
    f = CFG.FAMILIES[fam]; out = {"rung": f["rung"]}
    prs = list(itertools.combinations(f["order"], 2))
    for c in XS[1:]:
        v = [PAIRS.get((a, b, c), np.nan) for a, b in prs]
        out[c] = 0.0 if not prs else (float(np.mean(v)) if not np.isnan(v).any() else np.nan)
    return out
X = pd.DataFrame({f: x_of(f) for f in CFG.FAMILIES}).T
X.insert(0, "ladder", [CFG.FAMILIES[f]["ladder"] for f in X.index]); X.insert(1, "languages", [CFG.FAMILIES[f]["label"] for f in X.index])
X.to_csv(f"{OUT}/relatedness_per_family.csv")

# ------------------------------------------------------------------ Y: one row per run
R = {}                                                            # label -> {measure: value}
def put(label, **kw):
    R.setdefault(label, {}).update({k: v for k, v in kw.items()})

# persistence + self size
for d in sorted(glob.glob(f"{A}/persistence/*")):
    label = os.path.basename(d); gaps = []
    for f in sorted(glob.glob(f"{d}/pers_p*.csv.gz")):
        try:
            p = pd.read_csv(f, usecols=["phase_a", "layer", "in_self", "valid", "persistence"])
        except Exception:
            continue
        ph = int(p["phase_a"].iloc[0])
        if ph < FIRST or not ok_phase(label, ph + 1):
            continue
        g = p[p["valid"] == 1].groupby(["layer", "in_self"])["persistence"].mean().unstack()
        if 0 in g and 1 in g:
            gaps.append(dict(self=g[1].mean(), task=g[0].mean()))
    if gaps:
        g = pd.DataFrame(gaps)
        put(label, persistence_self=g["self"].mean(), persistence_task=g["task"].mean(), persistence_gap=(g["self"] - g["task"]).mean(), n_transitions=len(g))
for f in sorted(glob.glob(f"{A}/sizes/*/sizes.csv")):
    label = os.path.basename(os.path.dirname(f)); s = pd.read_csv(f).drop_duplicates(["phase", "layer", "self_def"], keep="last")
    s = s[(s["self_def"] == "all the model's languages") & (s["phase"] >= FIRST)]
    s = s[np.array([ok_phase(label, p) for p in s["phase"]], dtype=bool)]
    if len(s):
        put(label, self_size_pct=float((100 * s["n_self"] / s["n_alive"].clip(lower=1)).mean()))

# lesion without training (all 8 layers at once)
for f in sorted(glob.glob(f"{A}/static/*/static.csv")):
    label = os.path.basename(os.path.dirname(f)); s = pd.read_csv(f)
    s = s[(s["scope"].astype(str) == "all").values & np.array([ok_phase(label, p) for p in s["phase"]], dtype=bool)]
    if not len(s) or "base_loss" not in s:
        continue
    s["group"] = s["cond"].str.split("@").str[0]; s["pct"] = 100 * s["d_loss"] / s["base_loss"]
    for mode, name in (("shuffle", "static_shuffle"), ("lesion", "static_reinit")):
        q = s[s["mode"] == mode]
        w = q.groupby(["phase", "group"])["pct"].mean().unstack()
        if "self" in w and "task" in w:
            put(label, **{name: (w["self"] - w["task"]).mean(), name + "_self": w["self"].mean(), name + "_task": w["task"].mean()})
        if mode == "shuffle":
            c = q.dropna(subset=["d_chrf"]).groupby(["phase", "group"])["d_chrf"].mean().unstack()
            if "self" in c and "task" in c:
                put(label, static_chrf=(c["self"] - c["task"]).mean())

# lesion, then training: curves
def curve_gaps(pattern):
    """per (label, start phase): extra loss of self and of task in % of the no-lesion loss; 'avg' from step 100 on and 'end' at the last step"""
    rows = []
    for f in sorted(glob.glob(pattern)):
        label = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if label.startswith("fresh"):
            continue
        try:
            c = pd.read_csv(f); ph = int(str(c["start"].iloc[0]).rsplit("_p", 1)[1])
        except Exception:
            continue
        if not ok_phase(label, ph) or not (c["cond"] == "none").any():
            continue
        none = c[c["cond"] == "none"].groupby("step")["val_loss"].mean(); last = c["step"].max(); row = dict(label=label, phase=ph)
        for cond, q in c[c["cond"] != "none"].groupby("cond"):
            g = cond.split("@")[0]
            pct = 100 * (q.groupby("step")["val_loss"].mean() - none) / none
            late = pct[pct.index >= 100] if (pct.index >= 100).any() else pct
            row[g + "_avg"], row[g + "_end"] = float(late.mean()), float(pct.get(last, np.nan))
        rows.append(row)
    return pd.DataFrame(rows)

per_ck = {}
B = curve_gaps(f"{A}/train_next/*/p*/curves.csv"); per_ck["next"] = B
if len(B) and {"self_end", "task_end"} <= set(B.columns):
    for label, q in B.groupby("label"):
        put(label, next_end=(q["self_end"] - q["task_end"]).mean(), next_end_self=q["self_end"].mean(), next_end_task=q["task_end"].mean(), n_next=len(q))
held = {}
for name in CFG.HELDOUTS:
    H = curve_gaps(f"{A}/heldout_{name}/*/p*/curves.csv"); per_ck[name] = H
    if len(H) and {"self_avg", "task_avg"} <= set(H.columns):
        for label, q in H.groupby("label"):
            held.setdefault(label, {})[name] = dict(avg=(q["self_avg"] - q["task_avg"]).mean(), end=(q["self_end"] - q["task_end"]).mean(),
                                                     s=q["self_avg"].mean(), t=q["task_avg"].mean(), n=len(q))
for label, d in held.items():
    put(label, unseen_avg=np.mean([v["avg"] for v in d.values()]), unseen_end=np.mean([v["end"] for v in d.values()]),
        unseen_avg_self=np.mean([v["s"] for v in d.values()]), unseen_avg_task=np.mean([v["t"] for v in d.values()]),
        n_unseen=int(sum(v["n"] for v in d.values())), **{f"unseen_{n}": v["avg"] for n, v in d.items()})

# forgetting of the language learned just before
for d in sorted(glob.glob(f"{A}/train_next/*")):
    label = os.path.basename(d); fam = fam_of(label); vals = []
    if fam not in CFG.FAMILIES or len(CFG.FAMILIES[fam]["order"]) < 2:
        continue
    for f in sorted(glob.glob(f"{d}/p*/others.csv")):
        try:
            o = pd.read_csv(f); ph = int(str(o["start"].iloc[0]).rsplit("_p", 1)[1])
        except Exception:
            continue
        if not ok_phase(label, ph):
            continue
        o = o[o["lang"] == CFG.trained_lang(fam, ph)]; o["group"] = o["cond"].str.split("@").str[0]
        a = o.groupby("group")["after"].mean()
        if {"none", "self", "task"} <= set(a.index):
            vals.append(100 * (a["self"] - a["task"]) / a["none"])
    if vals:
        put(label, forgetting=float(np.mean(vals)))

# training quality and plasticity
for label in list(R):
    fam = fam_of(label)
    for f in [f"{A}/training/{CFG.run_name(fam, label.rsplit('_s', 1)[-1])}_phases.jsonl"] if fam in CFG.FAMILIES else []:
        if os.path.exists(f):
            rows = [json.loads(l) for l in open(f) if l.strip()]
            ch = {}
            for r in rows:
                if r.get("phase", 0) > 0 and isinstance(r.get("chrf_masked"), dict) and r.get("lang") in r["chrf_masked"]:
                    ch[r["lang"]] = r["chrf_masked"][r["lang"]]            # chrF of each language right after its own latest phase
            onset = CFG.plasticity_onset(rows) if len(CFG.FAMILIES[fam]["order"]) > 1 else None      # not defined for a one-language run
            vl = [(r.get("val_masked") or {}).get(r.get("lang")) for r in rows if r.get("phase", 0) > 0]
            vl = [v for v in vl if v is not None]
            put(label, val_loss_last_vs_best_pct=100 * (vl[-1] / min(vl) - 1) if vl else np.nan)
            put(label, chrf_after_own_phase=float(np.mean(list(ch.values()))) if ch else np.nan, phases_trained=max(r["phase"] for r in rows),
                plasticity_lost_at=onset if onset is not None else np.nan)

P = pd.DataFrame(R).T.apply(pd.to_numeric, errors="coerce")
P.index.name = "label"
P.insert(0, "family", [fam_of(l) for l in P.index])
P = P[P["family"].isin(CFG.FAMILIES)]
for c in ("ladder", "languages"):
    P.insert(1, c, [X.loc[f, c] for f in P["family"]])
for c in XS:
    P[c] = [X.loc[f, c] for f in P["family"]]
P.to_csv(f"{OUT}/per_run.csv")
for k, d in per_ck.items():
    if len(d):
        d.to_csv(f"{OUT}/per_checkpoint_{k}.csv", index=False)

YS = [y for y in ["unseen_avg", "unseen_end", "next_end", "forgetting", "static_shuffle", "static_reinit", "static_chrf", "persistence_gap"] if y in P.columns]
YN = {"unseen_avg": "Unseen languages: extra loss, self minus task\n(% of no-lesion loss, average from step 100)", "unseen_end": "Unseen languages, last step\n(self minus task, %)",
      "next_end": "Next language, last step\n(self minus task, %)", "forgetting": "Forgetting of the language before\n(self minus task, %)",
      "static_shuffle": "No training, weights shuffled\n(loss rise, self minus task, %)", "static_reinit": "No training, re-initialised\n(loss rise, self minus task, %)",
      "static_chrf": "No training, weights shuffled\n(chrF points lost, self minus task)", "persistence_gap": "Persistence score\n(self minus task)"}
extra = [c for c in P.columns if c.startswith("unseen_") and c[7:] in CFG.HELDOUTS]
num = [c for c in P.columns if c not in ("family", "ladder", "languages")]
if len(P) and num:
    F = P.astype({c: float for c in num}).groupby("family")[num].agg(["mean", "std", "count"]); F = F.reindex([f for f in CFG.FAMILIES if f in F.index])
    F.columns = [f"{a}_{b}" for a, b in F.columns]; F.to_csv(f"{OUT}/per_family.csv")

# ------------------------------------------------------------------ trend: every Y against every X
from scipy import stats
T = []
for y in YS + extra:
    for x in XS:
        for lad in ["hindi", "romance", "both"]:
            q = P if lad == "both" else P[P["ladder"] == lad]
            q = q[[x, y]].astype(float).dropna()
            if len(q) < 4 or q[x].nunique() < 3:
                continue
            rho, p = stats.spearmanr(q[x], q[y])
            cont = q[q[x] > 0]                                    # without the one-language runs: is there a trend among the continual runs alone?
            rho2, p2 = stats.spearmanr(cont[x], cont[y]) if (len(cont) >= 4 and cont[x].nunique() >= 3) else (np.nan, np.nan)
            T.append({"y": y, "x": x, "ladder": lad, "runs": len(q), "spearman": rho, "p": p, "spearman_continual_only": rho2, "p_continual_only": p2})
T = pd.DataFrame(T); T.to_csv(f"{OUT}/trend.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
lines = ["RELATEDNESS CAMPAIGN: importance of the self (self minus task, the same lesion everywhere) against how related a run's languages are.",
         f"Lesion: {CFG.FIXED_N} neurons per layer, self against the same number of task neurons; weights shuffled unless it says re-initialised. Checkpoints from phase {FIRST} on, before any loss of plasticity.", "",
         "=== relatedness of every kind of run (average distance between its languages; 0 = one language) ===", X.round(3).to_string(), "",
         "=== every measure, average over the seeds (mean) ==="]
show = [c for c in YS + extra + ["self_size_pct", "chrf_after_own_phase", "val_loss_last_vs_best_pct", "plasticity_lost_at"] if c in P.columns]
if len(P):
    lines += [P.groupby("family")[show].mean().reindex([f for f in CFG.FAMILIES if f in set(P["family"])]).round(3).to_string(), "",
              "=== spread over the seeds (standard deviation) ===", P.groupby("family")[show].std().reindex([f for f in CFG.FAMILIES if f in set(P["family"])]).round(3).to_string(), ""]
if len(T):
    lines += ["=== trend (Spearman rank correlation over the runs; +1 = importance rises with distance). 'continual only' leaves the one-language runs out ===",
              T[T["x"].isin(["rung", "token_distance", "genetic", "featural"])].round(3).to_string(index=False), ""]
txt = "\n".join(lines); print(txt); open(f"{OUT}/report.txt", "w").write(txt + "\n")

# ------------------------------------------------------------------ figures
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    XP = [x for x in ["rung", "token_distance", "genetic", "featural"] if P[x].notna().any()] if len(P) else []
    XN = {"rung": "Position on the ladder\n(0 = one language ... most distant)", "token_distance": "Token distance between the languages\n(our data, our tokenizer)",
          "genetic": "Genetic distance (URIEL)", "featural": "Featural distance (URIEL)"}
    def panel(ax, x, y, label_points=False):
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.axhline(0, color="#888888", lw=0.8, ls=":"); ax.grid(color="#F0F0F0", lw=0.7); ax.set_axisbelow(True)
        for lad in ["hindi", "romance"]:
            q = P[P["ladder"] == lad][["family", x, y]].dropna()
            if not len(q):
                continue
            ax.scatter(q[x].astype(float), q[y].astype(float), s=13, color=LAD_COL[lad], alpha=0.35, linewidths=0, zorder=2)
            g = q.astype({x: float, y: float}).groupby("family").agg(x=(x, "mean"), m=(y, "mean"), sd=(y, "std")).sort_values("x")
            ax.errorbar(g["x"], g["m"], yerr=g["sd"].fillna(0), color=LAD_COL[lad], lw=1.8, marker="o" if lad == "hindi" else "s", ms=6.5, capsize=3,
                        markeredgecolor="white", markeredgewidth=1.2, label=LAD_NAME[lad], zorder=3)
            if label_points:
                for fam, r in g.iterrows():
                    ax.annotate(CFG.FAMILIES[fam]["label"].replace(", ", "\n"), (r["x"], r["m"]), textcoords="offset points", xytext=(7, 6), fontsize=7.5, color="#333333")
        t = T[(T["y"] == y) & (T["x"] == x)] if len(T) else T
        s = "   ".join(f"{LAD_NAME.get(r['ladder'], 'both').split()[0]}: {r['spearman']:+.2f}" for _, r in t.iterrows())
        lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + 0.22 * (hi_ - lo_))                  # room for the labels
        if s and not label_points:
            ax.text(0.02, 0.98, "rank correlation   " + s, transform=ax.transAxes, va="top", fontsize=7.6, color="#444444")
    if len(P) and YS and XP:
        fig, axs = plt.subplots(len(YS), len(XP), figsize=(4.4 * len(XP), 3.2 * len(YS)), squeeze=False)
        for i, y in enumerate(YS):
            for j, x in enumerate(XP):
                panel(axs[i, j], x, y)
                if j == 0:
                    axs[i, j].set_ylabel(YN[y], fontsize=8.6)
                if i == len(YS) - 1:
                    axs[i, j].set_xlabel(XN[x], fontsize=9)
        axs[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
        fig.text(0.01, 0.004, f"Every row = one candidate measure of the importance of the self (self minus task; above the dotted line = the self matters more). Every column = one measure of how far apart a run's languages are.\n"
                 f"Large marker = average of the seeds with its standard deviation, small dots = single runs. The same lesion everywhere: {CFG.FIXED_N} neurons per layer.", fontsize=8.3, color="#555555")
        fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{OUT}/importance_vs_relatedness.png", dpi=130); plt.close(fig)
    if len(P) and "unseen_avg" in P.columns:
        ys = ["unseen_avg"] + extra
        fig, axs = plt.subplots(1, len(ys), figsize=(4.6 * len(ys), 4.4), squeeze=False)
        for j, y in enumerate(ys):
            panel(axs[0, j], "rung", y, label_points=(j == 0))
            axs[0, j].set_title("Average of the held-out languages" if y == "unseen_avg" else y[7:].capitalize(), fontsize=10, loc="left")
            axs[0, j].set_xlabel(XN["rung"], fontsize=9); axs[0, j].set_xticks(range(0, 5))
        axs[0, 0].set_ylabel(YN["unseen_avg"], fontsize=9); axs[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
        fig.tight_layout(); fig.savefig(f"{OUT}/ladder.png", dpi=130); plt.close(fig)
    cols = [c for c in ["chrf_after_own_phase", "self_size_pct"] if c in P.columns]
    if len(P) and cols:
        fig, axs = plt.subplots(1, len(cols), figsize=(6.2 * len(cols), 4.2), squeeze=False)
        fams = [f for f in CFG.FAMILIES if f in set(P["family"])]
        for j, c in enumerate(cols):
            ax = axs[0, j]; g = P.astype({c: float}).groupby("family")[c].agg(["mean", "std"]).reindex(fams)
            ax.bar(range(len(fams)), g["mean"], yerr=g["std"].fillna(0), color=[LAD_COL[CFG.FAMILIES[f]["ladder"]] for f in fams], capsize=3, width=0.7)
            ax.set_xticks(range(len(fams))); ax.set_xticklabels([CFG.FAMILIES[f]["label"].replace(", ", "\n") for f in fams], fontsize=7.5)
            ax.set_title({"chrf_after_own_phase": "Translation quality: chrF of each language right after its own last phase (average)",
                          "self_size_pct": "Size of the self (% of a layer's working neurons)"}[c], fontsize=9.5, loc="left")
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.tight_layout(); fig.savefig(f"{OUT}/training.png", dpi=130); plt.close(fig)
except Exception as e:
    print(f"(figures skipped: {type(e).__name__}: {e})")
print("written:", OUT)
