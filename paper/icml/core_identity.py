"""paper/icml/core_identity.py: does the SAME set of neurons stay the core? (existing persistence tables, no GPU)
Neuron indices are fixed within a model, so membership can be compared across checkpoints directly.
Jaccard overlap of the core's neuron indices between checkpoints, against the overlap two random sets of the same sizes would have."""
import glob, os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows = []
for d in sorted(glob.glob(os.path.join(R, "analysis/v19/persistence/*"))):
    M = {}
    for f in sorted(glob.glob(d + "/pers_p*.csv.gz")):
        x = pd.read_csv(f, usecols=["family", "phase_a", "layer", "neuron", "in_self", "alive"])
        p = int(x.phase_a.iloc[0]); fam = x.family.iloc[0]
        for L, g in x.groupby("layer"):
            g = g.sort_values("neuron"); M[(p, L)] = (g.in_self.values.astype(bool) & (g.alive.values == 1), g.alive.values == 1)
    phases = sorted({p for p, _ in M}); layers = sorted({L for _, L in M})
    for L in layers:
        for a in phases:
            for lag in [1, 3, 6, 12, 23]:
                b = a + lag
                if a < 6 or (b, L) not in M: continue
                A, al = M[(a, L)]; B, bl = M[(b, L)]; N = int((al | bl).sum())
                inter, uni = (A & B).sum(), (A | B).sum()
                ex = A.sum() * B.sum() / N; chance = ex / (A.sum() + B.sum() - ex)
                rows.append({"model": os.path.basename(d), "family": fam, "layer": L, "side": "encoder" if L.startswith("enc") else "decoder", "phase": a, "lag": lag,
                             "jaccard": inter / max(uni, 1), "chance": chance, "kept": inter / max(A.sum(), 1), "kept_chance": B.sum() / N})
D = pd.DataFrame(rows); D["kind"] = np.where(D.family.str.endswith("only"), "one language", "three languages")
D.to_csv(os.path.join(R, "paper/icml/figs/core_identity_raw.csv.gz"), index=False)
pd.set_option("display.width", 220)
g = lambda keys: D.groupby(keys + ["model"])[["jaccard", "chance", "kept", "kept_chance"]].mean().groupby(keys).mean().round(3)
print("=== by lag (phases apart), all layers ==="); print(g(["kind", "lag"]).to_string())
print("\n=== lag 1 and lag 23 by side ==="); print(g(["kind", "side", "lag"]).query("lag in [1, 3, 23]").to_string())
print("\n=== by set, lag 1 / 3 / 23 ==="); print(D[D.lag.isin([1, 3, 23])].groupby(["family", "lag", "model"])[["jaccard", "chance", "kept"]].mean().groupby(["family", "lag"]).mean().round(3).unstack("lag").to_string())
