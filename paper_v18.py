"""paper_v18.py: two figures in the format of the robot paper (arXiv 2603.24350). CPU only, reads results already in the repo.

  python paper_v18.py

1. self_task_over_cycles.png   (the paper's figure 4: persistence score on top, sub-network sizes below, against training cycle)
     columns: Hindi only (constant task) | related | distant.   Lines: self and task, encoder layers and decoder layers (average of the 4 layers).
     Thin line = median over the runs, bars = middle half of the runs. Dashed = average over the checkpoints used for analysis.
     From analysis/v14/persistence (per-neuron persistence of every transition) and analysis/v14/sizes.
2. maps_sample.png, maps_<model>_all_layers.png   (the paper's figure 3: reordered co-firing matrix, self block first, per-neuron persistence below)
     From analysis/v11/matrix (seed-0 runs: related phase 13 -> 14, distant phase 40 -> 41, Hindi only phase 40 -> 41).
Writes analysis/v18/.
"""
import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import v14_config as CFG

A = os.path.join(CFG.REPO, "analysis"); OUT = os.path.join(A, "v18"); os.makedirs(OUT, exist_ok=True)
FAMS = ["hindi", "related", "distant"]
HEAD = {"hindi": "Constant Task (Hindi only)", "related": "Continual, related languages\n(Hindi, Gujarati, Punjabi)", "distant": "Continual, distant languages\n(Hindi, Chinese, Arabic)"}
COL = {("enc", "self"): "#1F3B5C", ("enc", "task"): "#6FA3D8", ("dec", "self"): "#7A4A1E", ("dec", "task"): "#F0A860"}
LAB = {("enc", "self"): "Encoder — Self Sub-Network", ("enc", "task"): "Encoder — Task Sub-Network",
       ("dec", "self"): "Decoder — Self Sub-Network", ("dec", "task"): "Decoder — Task Sub-Network"}
N_PH = CFG.N_PHASES; START = CFG.HEADLINE_FROM[0]            # phase 6: the averages (and the headline numbers) use checkpoints from here on
LESION_START = CFG.LESION_PHASES[0]                           # phase 4: the lesion and freeze tests start here
fam_of = lambda label: label.rsplit("_", 1)[0]

# ------------------------------------------------------------------ figure 1: self and task over cycles
def over_cycles():
    P = []
    for f in sorted(glob.glob(f"{A}/v14/persistence/*/pers_p*.csv.gz")):
        d = pd.read_csv(f, usecols=["model", "phase_b", "layer", "in_self", "valid", "persistence"])
        d = d[(d["valid"] == 1) & (d["phase_b"] <= N_PH)]
        if not len(d):
            continue
        g = d.groupby(["model", "phase_b", "layer", "in_self"])["persistence"].mean().reset_index()
        P.append(g)
    P = pd.concat(P); P["side"] = P["layer"].str[:3]; P["group"] = np.where(P["in_self"] == 1, "self", "task"); P["family"] = P["model"].map(fam_of)
    P = P.groupby(["family", "model", "phase_b", "side", "group"])["persistence"].mean().reset_index().rename(columns={"phase_b": "phase", "persistence": "y"})
    S = []
    for f in sorted(glob.glob(f"{A}/v14/sizes/*/sizes.csv")):
        label = os.path.basename(os.path.dirname(f)); fam = fam_of(label); d = pd.read_csv(f)
        want = "Hindi only" if CFG.FAMILIES[fam]["only"] else "all the model's languages"
        d = d[(d["self_def"] == want) & (d["phase"] <= N_PH)].drop_duplicates(["phase", "layer"], keep="last")
        d = d.melt(id_vars=["phase", "layer"], value_vars=["n_self", "n_task"], var_name="group", value_name="y")
        d["group"] = d["group"].str[2:]; d["side"] = d["layer"].str[:3]; d["family"], d["model"] = fam, label
        S.append(d.groupby(["family", "model", "phase", "side", "group"])["y"].mean().reset_index())
    S = pd.concat(S)
    P.to_csv(f"{OUT}/persistence_over_cycles.csv", index=False); S.to_csv(f"{OUT}/sizes_over_cycles.csv", index=False)

    fig, axs = plt.subplots(2, 3, figsize=(17, 9.6))
    report = []
    for r, (T, ylab) in enumerate([(P, "Persistence Score"), (S, "Sub-network Sizes")]):
        for c, fam in enumerate(FAMS):
            ax = axs[r, c]; q = T[T["family"] == fam]
            for key in COL:
                z = q[(q["side"] == key[0]) & (q["group"] == key[1])]
                if not len(z):
                    continue
                st = z.groupby("phase")["y"].agg(med="median", lo=lambda x: x.quantile(0.25), hi=lambda x: x.quantile(0.75)).reset_index()
                x = st["phase"] / 3
                ax.errorbar(x, st["med"], yerr=[st["med"] - st["lo"], st["hi"] - st["med"]], color=COL[key], lw=1.6, elinewidth=0.9, alpha=0.75, label=LAB[key] if (r, c) == (0, 0) else None)
                avg = z[z["phase"] >= START].groupby("model")["y"].mean().mean()
                ax.plot([START / 3, N_PH / 3], [avg, avg], color=COL[key], lw=3, ls=(0, (4, 2)))
                report.append({"row": ylab, "language set": fam, "side": key[0], "group": key[1], "average from phase %d on" % START: avg, "runs": z["model"].nunique()})
            ax.axvline(START / 3, color="#999999", lw=1, ls=":")
            if r == 0:
                ax.set_ylim(0, 1.0); ax.set_title(HEAD[fam], fontsize=15, fontweight="bold", pad=10)
            else:
                ax.set_ylim(0, 2560); ax.text(START / 3 + 0.08, 2560 * 0.96, f"checkpoints used for analysis\nstart here (phase {START})", fontsize=9.5, color="#555555", va="top")
            ax.set_xlim(0, N_PH / 3); ax.set_xticks(range(0, N_PH // 3 + 1)); ax.set_xlabel("Cycle (1 cycle = 3 phases)", fontsize=11)
            if c == 0:
                ax.set_ylabel(ylab + ("" if r == 0 else "\n(neurons, of 2,560 per layer)"), fontsize=15, fontweight="bold")
    R = pd.DataFrame(report); R.to_csv(f"{OUT}/over_cycles_averages.csv", index=False)
    # the self minus task gap in persistence, written into each top panel (as the paper does in words)
    for c, fam in enumerate(FAMS):
        g = R[(R["row"] == "Persistence Score") & (R["language set"] == fam)].set_index(["side", "group"])["average from phase %d on" % START]
        txt = "\n".join(f"{'Encoder' if s == 'enc' else 'Decoder'}: self {g[(s, 'self')]:.2f}, task {g[(s, 'task')]:.2f}  (gap {g[(s, 'self')] - g[(s, 'task')]:.3f})" for s in ("enc", "dec"))
        axs[0, c].text(0.97, 0.05, txt, transform=axs[0, c].transAxes, ha="right", va="bottom", fontsize=10.5, color="#222222")
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([0], [0], color="#222222", lw=3, ls=(0, (4, 2)))); l.append(f"Average (phase {START} to {N_PH})")
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=11)
    fig.text(0.01, 0.045, f"Thin line = median over the runs of that kind (Hindi only 4, related 5, distant 4), bars = middle half of the runs. Encoder / decoder = average of its 4 MLP layers. "
             f"Persistence at cycle x = between the checkpoint before and the one at x.\nSelf = largest co-firing group of a layer (|correlation| >= {CFG.TAU}), found again at every checkpoint. "
             f"Lesion and freeze tests use the checkpoints from phase {LESION_START} on; these averages and the headline persistence numbers from phase {START} on.", fontsize=8.8, color="#555555")
    fig.tight_layout(rect=(0, 0.085, 1, 1)); fig.savefig(f"{OUT}/self_task_over_cycles.png", dpi=140); plt.close(fig)
    print(R.round(3).to_string(index=False))

# ------------------------------------------------------------------ figure 2: co-firing map + persistence (the paper's figure 3)
M = os.path.join(A, "v11", "matrix")
NICE = {"related": "Related (Hindi, Gujarati, Punjabi)", "distant": "Distant (Hindi, Chinese, Arabic)", "hindi": "Constant task (Hindi only)"}
VMAX = 0.06                                                   # colour scale of the maps: the cell averages are small (see the note under the figure)
LNAME = lambda L: f"{'Encoder' if L.startswith('enc') else 'Decoder'} layer {int(L[3]) + 1}"

def one_map(fig, spec, model, L, PN, title=True):
    """one unit of the paper's figure: colour strip (self block dark), reordered matrix, per-neuron persistence in the same order"""
    gs = spec.subgridspec(3, 1, height_ratios=[0.045, 1, 0.33], hspace=0.06)
    R = np.load(f"{M}/R_{model}_{L}.npy").astype(np.float32); n = R.shape[0]; k = 2560 // n
    d = PN[(PN["model"] == model) & (PN["layer"] == L)].sort_values("position")
    n_self, n_alive = int(d["in_self"].sum()), int(d["alive"].sum())
    ax0 = fig.add_subplot(gs[0]); strip = np.zeros(2560)
    strip[n_self:] = np.linspace(0.12, 1.0, 2560 - n_self)
    ax0.imshow(strip[None, :], cmap="turbo", vmin=0, vmax=1, aspect="auto", extent=(0, 2560, 0, 1)); ax0.set_xticks([]); ax0.set_yticks([])
    if title:
        ax0.set_title(f"{LNAME(L)}", fontsize=11.5, fontweight="bold")
    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(R, cmap="Reds", vmin=0, vmax=VMAX, aspect="auto", interpolation="nearest", extent=(0, n * k, n * k, 0))
    ax1.plot([0, n_self, n_self, 0, 0], [0, 0, n_self, n_self, 0], color="#111111", lw=1.4)
    ax1.axvline(n_self, color="#111111", lw=0.7); ax1.axhline(n_self, color="#111111", lw=0.7)
    ax1.set_xlim(0, 2560); ax1.set_ylim(2560, 0); ax1.set_xticks([]); ax1.set_yticks([])
    ax1.text(n_self / 2, n_self / 2, f"self\n{n_self}", ha="center", va="center", fontsize=9, color="#111111", bbox=dict(fc="white", ec="none", alpha=0.6, pad=1.5))
    ax2 = fig.add_subplot(gs[2]); ok = d["valid"].values; x = d["position"].values; y = d["persistence"].values; isf = d["in_self"].values
    ax2.scatter(x[ok], y[ok], s=1.6, color="#4C72B0", alpha=0.35, linewidths=0)
    ms, mt = y[ok & isf].mean(), y[ok & ~isf].mean()
    ax2.plot([0, n_self], [ms, ms], color="#1F3B5C", lw=2.6); ax2.plot([n_self, n_alive], [mt, mt], color="#1F3B5C", lw=2.6)
    ax2.axvline(n_self, color="#111111", lw=0.7); ax2.axhline(1.0, color="#BBBBBB", lw=0.7, ls="--")
    ax2.text(n_self / 2, 0.06, f"self {ms:.2f}", ha="center", fontsize=8.5); ax2.text((n_self + n_alive) / 2, 0.06, f"task {mt:.2f}", ha="center", fontsize=8.5)
    ax2.set_xlim(0, 2560); ax2.set_ylim(0, 1.05); ax2.set_xticks([]); ax2.tick_params(labelsize=8)
    return ax1, ax2

def maps():
    PN = pd.read_csv(f"{M}/persistence_per_neuron.csv")
    info = PN.groupby("model")[["phase_a", "phase_b"]].first()
    note = (f"Top strip and matrix: the 2,560 MLP neurons of the layer, reordered so that neurons firing together sit together; the self (largest co-firing group, |correlation| >= 0.2) comes first, inside the box.\n"
            f"Matrix = strength of co-firing (|correlation| averaged over 8 x 8 neurons per cell; white = 0, darkest red = {VMAX} or more). Below: persistence score of every neuron in the same order\n"
            "(how well it keeps its activity and its links to the next checkpoint); thick lines = average of the self and of the task part. Seed-0 runs.")
    # (a) the sample: related on top, distant below; one encoder and one decoder layer each (the second layer of each side)
    show = ["enc1", "dec1"]
    fig = plt.figure(figsize=(12.5, 15.5)); outer = fig.add_gridspec(2, 1, hspace=0.13, top=0.94, bottom=0.075, left=0.07, right=0.98)
    for r, model in enumerate(["related", "distant"]):
        inner = outer[r].subgridspec(1, 2, wspace=0.10)
        for c, L in enumerate(show):
            ax1, ax2 = one_map(fig, inner[c], model, L, PN)
            if c == 0:
                ax1.set_ylabel(f"{NICE[model]}\ncheckpoint after phase {info.loc[model, 'phase_a']}", fontsize=11.5, fontweight="bold")
                ax2.set_ylabel(f"Persistence score\n(phase {info.loc[model, 'phase_a']} to {info.loc[model, 'phase_b']})", fontsize=9.5)
    fig.text(0.02, 0.012, note, fontsize=8.5, color="#555555")
    fig.savefig(f"{OUT}/maps_sample.png", dpi=130); plt.close(fig)
    # (b) every layer of each model, one page per model
    for model in ["related", "distant", "hindi"]:
        fig = plt.figure(figsize=(19, 12.5)); outer = fig.add_gridspec(2, 4, hspace=0.12, wspace=0.10, top=0.93, bottom=0.075, left=0.05, right=0.99)
        for i, L in enumerate(["enc0", "enc1", "enc2", "enc3", "dec0", "dec1", "dec2", "dec3"]):
            ax1, ax2 = one_map(fig, outer[i // 4, i % 4], model, L, PN)
            if i % 4 == 0:
                ax2.set_ylabel("Persistence score", fontsize=9.5)
        fig.suptitle(f"{NICE[model]}: checkpoint after phase {info.loc[model, 'phase_a']}, persistence to phase {info.loc[model, 'phase_b']}", fontsize=14, fontweight="bold")
        fig.text(0.02, 0.012, note, fontsize=8.5, color="#555555")
        fig.savefig(f"{OUT}/maps_{model}_all_layers.png", dpi=110); plt.close(fig)

over_cycles(); maps()
print("written:", OUT)
