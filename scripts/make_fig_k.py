"""Figure: test AUC against the number of clients K (non-IID, alpha = 0.5) for 0%, 50% and 75% interrupted clients.
Usage: python make_fig_k.py RUNS_FULL_CSV OUT.png"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9})
r = pd.read_csv(sys.argv[1], dtype=str)
r["auc"] = pd.to_numeric(r["auc"])
r = r[(r.kind == "federated") & (r.split == "noniid") & (r.recipe == "aug_pre_reg")
      & (pd.to_numeric(r.alpha, errors="coerce") == 0.5) & r.seed.isin([str(s) for s in range(42, 47)])]
LV = {4: (0, 2, 3), 8: (0, 4, 6), 16: (0, 8, 12)}
KS = (4, 8, 16)
METHODS = [("FedAvg (drops partial updates)", "fedavg", "discard", "#d62728", "o"),
           ("FedProx, $\\mu=0.1$ (keeps partial updates)", "fedprox", "accept", "#1f77b4", "s"),
           ("Standard objective, keeps partial updates", "fedavg", "accept", "#7f7f7f", "^")]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for j, (ax, share) in enumerate(zip(axes, ("0%", "50%", "75%"))):
    for label, algo, partial, col, mk in METHODS:
        if partial == "accept" and algo == "fedavg" and j != 2:
            continue
        xs, ms, sds = [], [], []
        for K in KS:
            d = r[(r.K == str(K)) & (r.algo == algo) & (r.partial == partial) & (r.interrupted == str(LV[K][j]))]
            if algo == "fedprox":
                d = d[d.mu == "0.1"]
            if len(d):
                xs.append(K); ms.append(d.auc.mean()); sds.append(d.auc.std(ddof=1) if len(d) > 1 else 0)
        if xs:
            ax.errorbar(xs, ms, yerr=sds, color=col, marker=mk, ms=5, capsize=3, lw=1.4, label=label)
    ax.set_xscale("log", base=2); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
    ax.set_title(f"{share} of clients interrupted per round", fontsize=9)
    ax.set_xlabel("Number of clients $K$"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Test AUC (mean $\\pm$ SD, 5 seeds)")
h, l = axes[2].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(sys.argv[2], dpi=300, bbox_inches="tight", facecolor="white")
print("saved", sys.argv[2])
