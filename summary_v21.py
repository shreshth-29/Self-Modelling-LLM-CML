"""summary_v21.py: tables for the v21 checks (exp_v21.py). Reads analysis/<root>/, writes analysis/<root>/summary/.

1. Lesion of the core in the ENCODER layers only or the DECODER layers only, then a new language.
   Cost = extra held-out loss in % of the no-lesion loss (same checkpoint, same training), average from step 100 on. chrF at the last step.
2. Per-neuron statistics, core against the other working neurons, plain and inside 10 bins of equal activity spread ("matched"):
     xling      decoder: correlation of the per-sentence average activity between two target languages
     sent_rel   decoder: the same inside one language (two halves of the tokens)
     xl_share   xling / sent_rel: how much of the reliable sentence signal is shared between languages
     eta2       share of the activity explained by which token the neuron sees       r_logfreq  correlation with the token's log frequency
     dla_kurt   decoder: how peaked the direct push on the output vocabulary is      dla_spec   decoder: difference between the scripts it pushes most and least
3. Share of neurons that the persistence matching pairs with their own index.
"""
import os, glob, argparse, numpy as np, pandas as pd
import v19_config as CFG
ap = argparse.ArgumentParser(); ap.add_argument("--root", default="v21"); ap.add_argument("--tiny", action="store_true"); args = ap.parse_args()
A = os.path.join(CFG.REPO, "analysis", args.root); OUT = os.path.join(A, "summary"); os.makedirs(OUT, exist_ok=True)
ORDER = list(CFG.FAMILIES); LABEL = {f: CFG.FAMILIES[f]["label"] for f in ORDER}
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
R = []
def say(s=""):
    print(s); R.append(str(s))
fam_of = lambda lab: lab[:lab.rfind("_")]
kind_of = lambda f: "one language" if f.endswith("only") else "three languages"

# ---------------------------------------------------------------- 1. encoder-only / decoder-only lesions
def cell(f):
    c = pd.read_csv(f); last = c.step.max()
    w = c.pivot_table(index="step", columns="cond", values="val_loss", aggfunc="mean"); sc = c[c.step == last].groupby("cond").score.mean()
    use = w[(w.index >= 100) | (w.index == last)] if last >= 100 else w[w.index > 0]
    return use, sc
rows = []
for f in sorted(glob.glob(os.path.join(A, "side_enc", "heldout_*", "*", "p*", "curves.csv"))):
    parts = f.split(os.sep); held, lab, ph = parts[-4].replace("heldout_", ""), parts[-3], int(parts[-2][1:])
    ue, se = cell(f)
    if "none" not in ue:
        continue
    r = {"family": fam_of(lab), "model": lab, "phase": ph, "language": held, "baseline_loss": ue["none"].mean(), "baseline_chrf": se.get("none", np.nan)}
    fd = f.replace(os.sep + "side_enc" + os.sep, os.sep + "side_dec" + os.sep)
    srcs = {"enc": (ue, se)}
    if os.path.exists(fd):
        srcs["dec"] = cell(fd)
    for side, (u, s) in srcs.items():
        for cond, name in [("self@1.0", "core"), ("task@1.0", "rand")]:
            if cond in u:
                idx = u.index.intersection(ue.index)
                r[f"{side}_{name}"] = float((100 * (u[cond].loc[idx] - ue["none"].loc[idx]) / ue["none"].loc[idx]).mean())
                r[f"{side}_{name}_chrf"] = float(s.get(cond, np.nan) - se.get("none", np.nan))
    rows.append(r)
Ld = pd.DataFrame(rows)
if len(Ld):
    Ld.to_csv(f"{OUT}/side_lesion_cells.csv", index=False)
    from scipy.stats import binomtest
    cols = [c for c in ["baseline_loss", "enc_core", "enc_rand", "dec_core", "dec_rand"] if c in Ld]
    g = Ld.groupby("family")[cols].mean(); g = g.loc[[f for f in ORDER if f in g.index]]
    for side in ["enc", "dec"]:
        if f"{side}_core" in g:
            g[f"{side} core/rand"] = g[f"{side}_core"] / g[f"{side}_rand"]
    gg = g.copy(); gg.index = [LABEL[f] for f in gg.index]
    say("=== 1. Lesion in one side only (640 shuffled neurons in each of its 4 layers), then a new language: cost in % of the no-lesion loss ===")
    say("enc = the 4 encoder layers, dec = the 4 decoder layers | core = core neurons, rand = the same number of random non-core neurons")
    say(gg.round(2).to_string())
    for side, nm in [("enc", "encoder"), ("dec", "decoder")]:
        if f"{side}_core" in Ld:
            d = Ld.dropna(subset=[f"{side}_core", f"{side}_rand"]); k, n = int((d[f"{side}_core"] > d[f"{side}_rand"]).sum()), len(d)
            say(f"{nm} only, all sets: core {d[f'{side}_core'].mean():.2f}% vs random {d[f'{side}_rand'].mean():.2f}% | core costs more in {k} of {n} cells"
                + (f" (sign test p = {binomtest(k, n, 0.5).pvalue:.2g})" if n >= 6 else "")
                + f" | chrF change: core {d[f'{side}_core_chrf'].mean():.2f}, random {d[f'{side}_rand_chrf'].mean():.2f}")
    if {"enc_core", "dec_core"} <= set(Ld):
        d = Ld.dropna(subset=["enc_core", "dec_core"]); k = int((d.enc_core > d.dec_core).sum())
        say(f"encoder core against decoder core: {d.enc_core.mean():.2f}% vs {d.dec_core.mean():.2f}% | the encoder lesion costs more in {k} of {len(d)} cells")
    g.reset_index().to_csv(f"{OUT}/side_lesion_by_set.csv", index=False)
else:
    say("(no one-side lesion results found)")

# ---------------------------------------------------------------- 2. per-neuron statistics
fs = sorted(glob.glob(os.path.join(A, "mech", "*", "mech_p*.csv.gz")))
if fs:
    M = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); M = M[M.alive == 1].copy()
    M["side"] = np.where(M.layer.str.startswith("enc"), "encoder", "decoder"); M["kind"] = M.family.map(kind_of)
    if "xling" in M:
        M["xl_share"] = np.where(M.sent_rel > 0.2, M.xling / M.sent_rel, np.nan)
    METRICS = [m for m in ["xling", "sent_rel", "xl_share", "eta2", "r_logfreq", "dla_kurt", "dla_spec", "dla_std"] if m in M]
    rows = []
    for (model, fam, ph, L), g in M.groupby(["model", "family", "phase", "layer"]):
        for col, tau in [("in_self", 0.20), ("in_self_30", 0.30)]:
            c, n = g[g[col] == 1], g[g[col] == 0]
            if len(c) < 20 or len(n) < 20:
                continue
            b = pd.qcut(g["std"].rank(method="first"), 10, labels=False)
            for m in METRICS:
                if g[m].notna().sum() < 40:
                    continue
                gaps = []
                for k in range(10):
                    gc, gn = g[(b == k) & (g[col] == 1)][m].dropna(), g[(b == k) & (g[col] == 0)][m].dropna()
                    if len(gc) >= 5 and len(gn) >= 5:
                        gaps.append(gc.mean() - gn.mean())
                rows.append({"model": model, "family": fam, "kind": kind_of(fam), "phase": ph, "layer": L, "side": "encoder" if L.startswith("enc") else "decoder", "tau": tau,
                             "metric": m, "core": c[m].mean(), "non_core": n[m].mean(), "diff": c[m].mean() - n[m].mean(), "diff_matched": np.mean(gaps) if gaps else np.nan})
    C = pd.DataFrame(rows)
    if len(C):
        C.to_csv(f"{OUT}/mech_cells.csv", index=False)
        T = C.groupby(["tau", "metric", "side", "kind", "model"])[["core", "non_core", "diff", "diff_matched"]].mean().groupby(["tau", "metric", "side", "kind"]).mean()
        pos = C.assign(p=C["diff"] > 0, pm=C.diff_matched > 0).groupby(["tau", "metric", "side", "kind"])[["p", "pm"]].mean() * 100
        T["core higher, % of cells"] = pos.p.round(0); T["matched: core higher, %"] = pos.pm.round(0); T["cells"] = C.groupby(["tau", "metric", "side", "kind"]).size()
        say("\n=== 2. Per-neuron statistics: core against the other working neurons (cell = model x phase x layer) ===")
        say("diff = core minus non-core | diff_matched = the same inside 10 bins of equal activity spread")
        for tau in sorted(C.tau.unique()):
            say(f"\ncore found at threshold {tau:.2f}:"); say(T.loc[tau].round(3).to_string())
        T.reset_index().to_csv(f"{OUT}/mech_summary.csv", index=False)
        if "xl_share" in set(C.metric):
            x = C[(C.metric == "xl_share") & (C.tau == 0.20) & (C.kind == "three languages")].groupby(["family", "model"])[["core", "non_core", "diff_matched"]].mean().groupby("family").mean()
            x = x.loc[[f for f in ORDER if f in x.index]]; x.index = [LABEL[f] for f in x.index]
            say("\nshare of the sentence signal that is shared between target languages (decoder, threshold 0.20), by set:"); say(x.round(3).to_string())
    ex = sorted(glob.glob(os.path.join(A, "mech", "*", "examples_p*.csv")))
    if ex:
        E = pd.concat([pd.read_csv(f) for f in ex], ignore_index=True); E.to_csv(f"{OUT}/token_examples.csv", index=False)
        say("\nexamples: the 5 token types a neuron is most active on (first model, last phase, encoder layer 3 and decoder layer 3):")
        e = E[(E.model == E.model.iloc[0]) & (E.phase == E.phase.max()) & E.layer.isin(["enc2", "dec2"])]
        for r in e.groupby(["layer", "group"]).head(4).itertuples():
            say(f"  {r.layer} {r.group:8s} neuron {r.neuron:4d} (eta2 {r.eta2}): {r.top_tokens}")
else:
    say("\n(no per-neuron statistics found)")

# ---------------------------------------------------------------- 3. is the matching the identity?
rows = []
for f in sorted(glob.glob(os.path.join(A, "persistence", "*", "pers_p*.csv.gz"))):
    d = pd.read_csv(f)
    if "self_match" not in d:
        continue
    d = d[(d.alive == 1) & (d.valid == 1)]
    for (L, c), g in d.groupby(["layer", "in_self"]):
        rows.append({"family": d.family.iloc[0], "kind": kind_of(d.family.iloc[0]), "model": d.model.iloc[0], "side": "encoder" if L.startswith("enc") else "decoder",
                     "group": "core" if c == 1 else "non-core", "own_index_pct": 100 * g.self_match.mean(), "n": len(g)})
H = pd.DataFrame(rows)
if len(H):
    say("\n=== 3. Persistence matching: % of neurons matched to their own index (between consecutive phases) ===")
    say(H.groupby(["kind", "side", "group"]).own_index_pct.mean().round(1).unstack("group").to_string())
    H.to_csv(f"{OUT}/matching_identity.csv", index=False)
open(f"{OUT}/report.txt", "w").write("\n".join(R) + "\n")
print(f"\nwrote {OUT}/report.txt")
