"""summary_v20.py: tables for the v20 checks (exp_v20.py). Reads analysis/<root>/, writes analysis/<root>/summary/.

1. Persistence gap (core minus the other working neurons), phases 6 -> 30, for the whole score and for its two halves:
     act   the neuron still fires on the same tokens          conn   the neuron is still linked to the same other neurons
   with the core found at threshold 0.20 and at 0.30.
2. Lesion, then learn a new language. Cost = extra held-out loss as a percent of the no-lesion loss of the same checkpoint with the same
   training, averaged from step 100 to the last step. Three groups of the same size: core | random non-core | matched non-core
   (matched to the lesioned core neurons on average activity, firing rate, activity spread and outgoing weight size).
     matched  threshold 0.20, 640 neurons per layer          tau30  threshold 0.30, up to 128 neurons per layer
"""
import os, glob, argparse, numpy as np, pandas as pd
import v19_config as CFG
ap = argparse.ArgumentParser(); ap.add_argument("--root", default="v20"); ap.add_argument("--tiny", action="store_true"); args = ap.parse_args()
A = os.path.join(CFG.REPO, "analysis", args.root); OUT = os.path.join(A, "summary"); os.makedirs(OUT, exist_ok=True)
ORDER = list(CFG.FAMILIES); LABEL = {f: CFG.FAMILIES[f]["label"] for f in ORDER}
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
R = []
def say(s=""):
    print(s); R.append(str(s))
fam_of = lambda lab: lab[:lab.rfind("_")]
MIN = 5 if args.tiny else 20

# ---------------------------------------------------------------- 1. persistence, whole score and the two halves
rows = []
for f in sorted(glob.glob(os.path.join(A, "persistence", "*", "pers_p*.csv.gz"))):
    d = pd.read_csv(f); d = d[(d.alive == 1) & (d.valid == 1)]
    if not len(d) or "pers_act" not in d:
        continue
    for col, tau in [("in_self", 0.20), ("in_self_30", 0.30)]:
        if col not in d:
            continue
        for L, g in d.groupby("layer"):
            c, n = g[g[col] == 1], g[g[col] == 0]
            if len(c) < MIN or len(n) < MIN:
                continue
            rows.append({"model": d.model.iloc[0], "family": d.family.iloc[0], "phase": int(d.phase_b.iloc[0]), "tau": tau, "layer": L,
                         "side": "encoder" if L.startswith("enc") else "decoder", "core_pct": 100 * len(c) / len(g),
                         **{f"{k}_core": c[k].mean() for k in ["persistence", "pers_act", "pers_conn"]},
                         **{f"{k}_gap": c[k].mean() - n[k].mean() for k in ["persistence", "pers_act", "pers_conn"]}})
P = pd.DataFrame(rows)
if len(P):
    P.to_csv(f"{OUT}/persistence_cells.csv.gz", index=False)
    cols = ["persistence_gap", "pers_act_gap", "pers_conn_gap", "core_pct"]
    T = P.groupby(["tau", "family", "model"])[cols].mean().groupby(["tau", "family"]).mean()
    T = T.rename(columns={"persistence_gap": "gap, whole score", "pers_act_gap": "gap, same firing only", "pers_conn_gap": "gap, same links only", "core_pct": "core % of layer"})
    say("=== 1. Persistence gap (core minus other working neurons), average of 8 layers and the phase transitions ===")
    for tau in sorted(P.tau.unique()):
        t = T.loc[tau]; t = t.loc[[f for f in ORDER if f in t.index]]; t.index = [LABEL[f] for f in t.index]
        say(f"\ncore found at threshold {tau:.2f}:"); say(t.round(3).to_string())
    T.reset_index().to_csv(f"{OUT}/persistence_halves.csv", index=False)
    S = P.groupby(["tau", "side", "family"])[["pers_act_gap", "pers_conn_gap"]].mean().groupby(["tau", "side"]).mean()
    say("\nby side (average of the sets): gap on same firing only | gap on same links only"); say(S.round(3).to_string())
    pos = P[P.tau == 0.20]
    say(f"\nshare of (model, layer, transition) cells with a positive gap at 0.20: whole {100 * (pos.persistence_gap > 0).mean():.1f}% | "
        f"same firing only {100 * (pos.pers_act_gap > 0).mean():.1f}% | same links only {100 * (pos.pers_conn_gap > 0).mean():.1f}%")
else:
    say("(no persistence files with the two halves found)")

# ---------------------------------------------------------------- 2. lesion, then a new language
rows = []
for f in sorted(glob.glob(os.path.join(A, "*", "heldout_*", "*", "p*", "curves.csv"))):
    parts = f.split(os.sep); pname, held, lab, ph = parts[-5], parts[-4].replace("heldout_", ""), parts[-3], int(parts[-2][1:])
    c = pd.read_csv(f); last = c.step.max()
    w = c.pivot_table(index="step", columns="cond", values="val_loss", aggfunc="mean")
    if "none" not in w:
        continue
    use = w[(w.index >= 100) | (w.index == last)] if last >= 100 else w[w.index > 0]
    r = {"pass": pname, "family": fam_of(lab), "model": lab, "phase": ph, "language": held, "baseline_loss": use["none"].mean()}
    nn = c[c.cond != "none"].groupby("cond").n_neurons.first()
    r["neurons"] = int(nn.max()) if len(nn) else 0
    for cond, name in [("self@1.0", "core"), ("task@1.0", "random"), ("look@1.0", "matched")]:
        if cond in use:
            r[name] = float((100 * (use[cond] - use["none"]) / use["none"]).mean())
            r[name + "_end"] = float(100 * (w[cond].loc[last] - w["none"].loc[last]) / w["none"].loc[last])
    rows.append(r)
Ld = pd.DataFrame(rows)
if len(Ld):
    Ld.to_csv(f"{OUT}/lesion_cells.csv", index=False)
    from scipy.stats import binomtest, wilcoxon
    TITLE = {"matched": "threshold 0.20, 640 neurons per layer", "tau30": "threshold 0.30, up to 128 neurons per layer"}
    say("\n=== 2. Lesion (weights shuffled), then a new language: cost in % of the no-lesion loss, average from step 100 on ===")
    say("core = lesion in the core | random = the same number of random non-core neurons | matched = non-core neurons matched to those core neurons")
    out = []
    for pname in [p for p in ["matched", "tau30"] if p in set(Ld["pass"])]:
        d = Ld[Ld["pass"] == pname].dropna(subset=["core"])
        g = d.groupby("family")[[c for c in ["baseline_loss", "neurons", "core", "random", "matched"] if c in d]].mean()
        g = g.loc[[f for f in ORDER if f in g.index]]
        for other in ["random", "matched"]:
            if other in d:
                g[f"core / {other}"] = g["core"] / g[other]
                g[f"core > {other} (cells)"] = [f"{int((d[d.family == f].core > d[d.family == f][other]).sum())} of {int((d.family == f).sum())}" for f in g.index]
        gg = g.copy(); gg.index = [LABEL[f] for f in gg.index]
        say(f"\n--- {pname}: {TITLE.get(pname, '')} ({len(d)} cells = model x start phase x new language) ---")
        say(gg.round(2).to_string())
        for other in ["random", "matched"]:
            if other in d and len(d) >= 6:
                k, n = int((d.core > d[other]).sum()), len(d)
                try:
                    pw = wilcoxon(d.core, d[other]).pvalue
                except Exception:
                    pw = float("nan")
                say(f"all sets together: core {d.core.mean():.2f}% vs {other} {d[other].mean():.2f}% | core costs more in {k} of {n} cells "
                    f"(sign test p = {binomtest(k, n, 0.5).pvalue:.2g}, Wilcoxon p = {pw:.2g})")
        g.insert(0, "pass", pname); out.append(g.reset_index())
    pd.concat(out).to_csv(f"{OUT}/lesion_by_set.csv", index=False)
else:
    say("(no lesion results found)")
open(f"{OUT}/report.txt", "w").write("\n".join(R) + "\n")
print(f"\nwrote {OUT}/report.txt")
