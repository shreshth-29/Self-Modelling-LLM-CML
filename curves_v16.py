"""curves_v16.py: learning curves after a lesion or a freeze: no lesion against self lesion against task lesion, step by step. CPU only.

  python curves_v16.py --src short     the trials already run (v14 + v15: 1,000 steps, 1,500 for Indonesian; validation loss only)
                                       -> analysis/v15/summary/curves_*.png, curves.csv
  python curves_v16.py --src long      the long retraining of v16 (validation loss, training loss, chrF on test and on training sentences)
                                       -> analysis/v16/summary/curves_*.png, curves.csv, report.txt

Every line = the average over the start checkpoints of one language set. Band = the middle half of the checkpoints (25% to 75%).
Two kinds of figure:  "abs" = the value itself, three lines (no lesion, self, task)
                      "diff" = the value minus that of the SAME checkpoint with no lesion, trained the same way (from step 50 on; zero = no difference)
"""
import os, glob, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import v14_config as CFG

ap = argparse.ArgumentParser(); ap.add_argument("--src", default="short", choices=["short", "long"]); args = ap.parse_args()
A14, A15, A16 = (os.path.join(CFG.REPO, "analysis", v) for v in ("v14", "v15", "v16"))
OUT = os.path.join(A15 if args.src == "short" else A16, "summary"); os.makedirs(OUT, exist_ok=True)
FAMS = ["hindi", "related", "distant"]
NAME = {"hindi": "Hindi only", "related": "Related (Hindi, Gujarati, Punjabi)", "distant": "Distant (Hindi, Chinese, Arabic)"}
WHAT = {"A": "then learn Indonesian (new language)", "B": "then learn the next language of the set", "C": "then train again on the same language"}
GREEK = {"A": "alpha", "B": "beta", "C": "gamma"}
COL = {"none": "#444444", "self": "#C8102E", "task": "#2A6F97"}
STY = {"none": ":", "self": "-", "task": "--"}
METRIC = {"val_loss": "validation loss", "train_loss": "training loss", "score": "chrF on test sentences", "train_score": "chrF on training sentences"}
fam_of = lambda label: label.rsplit("_", 1)[0]

def load(pattern, op, trial, keep=None):
    """long table: one row per (run, start checkpoint, condition, step) with the value and the value of the no-lesion copy of the same file"""
    out = []
    for f in sorted(glob.glob(pattern)):
        label = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if label.startswith("fresh"):
            continue
        c = pd.read_csv(f)
        if not (c["cond"] == "none").any():
            continue
        fam = fam_of(label)
        if trial == "B" and CFG.FAMILIES[fam]["only"]:
            continue
        ph = int(str(c["start"].iloc[0]).rsplit("_p", 1)[1])
        mets = [m for m in METRIC if m in c.columns]
        g = c.groupby(["cond", "step"])[mets].mean().reset_index()
        none = g[g["cond"] == "none"].set_index("step")[mets]
        for cond, q in g.groupby("cond"):
            if keep is not None and cond != "none" and cond not in keep:
                continue
            grp, size = ("none", "both") if cond == "none" else (cond.split("@")[0], "strong" if cond.endswith("@1.0") else "weak")
            if grp not in COL:
                continue
            for _, r in q.iterrows():
                for m in mets:
                    if pd.notna(r[m]):
                        out.append(dict(op=op, trial=trial, family=fam, label=label, phase=ph, group=grp, size=size, step=int(r["step"]), metric=m,
                                        value=float(r[m]), base=float(none.loc[r["step"], m]) if r["step"] in none.index else np.nan))
    return out

rows = []
if args.src == "short":
    rows += load(f"{A14}/train_heldout/*/p*/curves.csv", "lesion", "A", {"self@1.0", "task@1.0", "self@0.5"})
    rows += [r for r in load(f"{A15}/lesion_A_weak/*/p*/curves.csv", "lesion", "A", {"task@0.5"}) if r["group"] != "none"]
    rows += load(f"{A14}/train_next/*/p*/curves.csv", "lesion", "B", {"self@1.0", "task@1.0", "self@0.5"})
    rows += [r for r in load(f"{A15}/lesion_B_weak/*/p*/curves.csv", "lesion", "B", {"task@0.5"}) if r["group"] != "none"]
    rows += load(f"{A15}/lesion_C/*/p*/curves.csv", "lesion", "C")
    for t in "ABC":
        rows += load(f"{A15}/freeze_{t}/*/p*/curves.csv", "freeze", t)
else:
    for t in "ABC":
        rows += load(f"{A16}/long_{t}/*/p*/curves.csv", "lesion", t)
D = pd.DataFrame(rows)
if not len(D):
    print("no results found"); raise SystemExit(0)
D["diff"] = D["value"] - D["base"]
agg = D.groupby(["op", "trial", "family", "size", "group", "metric", "step"]).agg(
    value=("value", "mean"), v25=("value", lambda x: x.quantile(0.25)), v75=("value", lambda x: x.quantile(0.75)),
    diff=("diff", "mean"), d25=("diff", lambda x: x.quantile(0.25)), d75=("diff", lambda x: x.quantile(0.75)), checkpoints=("value", "size")).reset_index()
agg.to_csv(f"{OUT}/curves.csv", index=False)

def xpos(steps):
    """the evaluation steps are not evenly spaced (0, 50, 100, ... ): draw them evenly, labelled with the real step"""
    return {s: i for i, s in enumerate(sorted(steps))}

def figure(op, size, metric, kind):
    q0 = agg[(agg["op"] == op) & (agg["metric"] == metric) & (agg["size"].isin([size, "both"]))]
    if kind == "diff":
        q0 = q0[(q0["group"] != "none") & (q0["step"] >= 50)]
    q0 = q0.dropna(subset=["value" if kind == "abs" else "diff"])
    trials = [t for t in "ABC" if (q0["trial"] == t).any()]
    if not trials:
        return None
    verb = "lesion" if op == "lesion" else "freeze"
    fig, axs = plt.subplots(len(trials), 3, figsize=(13.5, 3.7 * len(trials)), squeeze=False)
    for i, t in enumerate(trials):
        qt = q0[q0["trial"] == t]; X = xpos(qt["step"].unique())
        for j, fam in enumerate(FAMS):
            ax = axs[i, j]; q = qt[qt["family"] == fam]
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            if not len(q):
                ax.text(0.5, 0.5, "does not exist:\na Hindi-only run knows one language" if fam == "hindi" else "no results", ha="center", va="center",
                        fontsize=9.5, color="#777777", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                for s_ in ("left", "bottom"):
                    ax.spines[s_].set_visible(False)
                continue
            if kind == "diff":
                ax.axhline(0, color="#444444", lw=1.0, ls=":")
            for grp in ("none", "self", "task"):
                z = q[q["group"] == grp].sort_values("step")
                if not len(z):
                    continue
                x = [X[s] for s in z["step"]]; y, lo, hi = (z["value"], z["v25"], z["v75"]) if kind == "abs" else (z["diff"], z["d25"], z["d75"])
                ax.fill_between(x, lo, hi, color=COL[grp], alpha=0.13, lw=0)
                ax.plot(x, y, color=COL[grp], ls=STY[grp], lw=2, marker="o", ms=3.5,
                        label={"none": f"no {verb}", "self": f"{verb} of self neurons", "task": f"{verb} of task neurons"}[grp])
            if kind == "abs" and metric.endswith("loss") and q["value"].max() > 2.5 * q["value"].min():
                ax.set_yscale("log"); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3g")); ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%.3g"))
                ax.tick_params(axis="y", which="minor", labelsize=7.5)
            ax.set_xticks(list(X.values())); ax.set_xticklabels([f"{s:,}" for s in X], fontsize=8, rotation=45 if len(X) > 9 else 0)
            ax.set_title(f"{NAME[fam]}   ({int(q['checkpoints'].max())} checkpoints)", fontsize=9.5, loc="left")
            ax.set_xlabel("training steps after the " + verb, fontsize=9)
            ax.grid(color="#F0F0F0", lw=0.7); ax.set_axisbelow(True)
            if i == 0 and j == 0:
                ax.legend(fontsize=8.5, frameon=False, loc="upper right" if metric.endswith("loss") or kind == "diff" else "lower right")
        tname = f"TRIAL {t}" if op == "lesion" else f"TRIAL {GREEK[t].upper()}"
        ylab = METRIC[metric] if kind == "abs" else f"{METRIC[metric]}\nminus the no-{verb} copy"
        axs[i, 0].set_ylabel(f"{tname}\n{verb}, {WHAT[t]}\n\n{ylab}", fontsize=8.8)
    sz = "about half of each layer" if size == "strong" else "about a quarter of each layer"
    note = (f"{verb.capitalize()} of {sz}, the same number of self and of task neurons. Lines = average over the start checkpoints, band = the middle half of them.\n"
            "The steps on the x axis are the evaluation steps, drawn evenly spaced.")
    if kind == "diff":
        better = "BELOW" if metric.endswith("loss") else "ABOVE"
        note += f"\nZero = same as the copy with no {verb}, trained the same way. {better} zero = better than that copy. Step 0 (before any training) is left out: it is far off this scale."
    fig.text(0.01, 0.006, note, fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.045 if kind == "diff" else 0.035, 1, 1))
    name = f"curves_{op}_{size}_{metric}_{kind}.png"; fig.savefig(f"{OUT}/{name}", dpi=140); plt.close(fig)
    return name

made = []
for op in sorted(D["op"].unique()):
    for size in ("strong", "weak"):
        for metric in [m for m in METRIC if (D["metric"] == m).any()]:
            for kind in ("abs", "diff"):
                if D[D["metric"] == metric].groupby(["label", "phase", "group", "size", "trial", "op"])["step"].nunique().max() < 3:
                    continue                                     # chrF was only measured at the first and the last step: no curve to draw
                n = figure(op, size, metric, kind)
                if n:
                    made.append(n)

# ---- the last step as a table: is the lesioned model still worse than the no-lesion copy at the end?
last = D[D["group"] != "none"].copy(); last = last[last["step"] == last.groupby(["op", "trial", "metric"])["step"].transform("max")]
T = last.groupby(["op", "trial", "metric", "size", "family", "group"]).agg(step=("step", "max"), no_lesion=("base", "mean"), value=("value", "mean"), diff=("diff", "mean"),
                                                                           checkpoints=("diff", "size"), worse_than_no_lesion=("diff", lambda x: int((x > 0).sum()))).reset_index()
T["percent"] = 100 * T["diff"] / T["no_lesion"]
T.to_csv(f"{OUT}/curves_last_step.csv", index=False)
pd.set_option("display.width", 250)
txt = ["LAST STEP: value of the lesioned / frozen model minus the same checkpoint left alone and trained the same way ('diff'; for a loss, above zero = worse).",
       "worse_than_no_lesion = in how many checkpoints diff is above zero (for chrF read it the other way round).", "",
       T.round(4).to_string(index=False)]
print("\n".join(txt)); open(f"{OUT}/curves_report.txt", "w").write("\n".join(txt) + "\n")
print("figures:", ", ".join(made)); print("written:", OUT)
