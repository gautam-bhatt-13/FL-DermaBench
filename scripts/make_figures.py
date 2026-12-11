"""Redraws the paper's Figures 4, 5 and 6 with the corrected interruption labels (0/4, 2/4, 3/4 clients).
Usage: python make_figures.py CHECKPOINT_DIR OUTPUT_DIR [SEEDS, default 42,43,44]
Only the main-study runs are used (IID: aug+pre+balanced, non-IID: aug+pre+reg; FedProx mu = 0.1)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10})

CK, OUT = sys.argv[1], sys.argv[2]
SEEDS = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "42,43,44").split(",")]
os.makedirs(OUT, exist_ok=True)
RED, BLUE = "tab:red", "tab:blue"
LEVELS = [(0, ""), (2, "_strag40"), (3, "_strag80")]
REC = {"iid": "aug_pre_bal", "noniid": "aug_pre_reg"}
HOSP = {"iid": "IID", "noniid": "Non-IID"}

def lab(n):
    return f"{n}/4 interrupted ({100 * n // 4}%)"

def run_name(split, algo, strag, seed):
    mu = "_mu0.1" if algo == "fedprox" else ""
    return f"fl_{algo}_{split}_K4_r18_28_{REC[split]}{mu}{strag}_s{seed}"

def load(name, f):
    p = os.path.join(CK, name, f)
    return json.load(open(p)) if os.path.exists(p) else None

cen = [load(f"central_r18_28_s{s}", "test.json") for s in SEEDS]
cen_auc = np.mean([c["auc"] for c in cen if c])
n_cen = sum(1 for c in cen if c)

# ---------------- Figure 4: mean test AUC per configuration
fig, ax = plt.subplots(figsize=(10, 4.6))
cases = [(s, n, st) for s in ("iid", "noniid") for n, st in LEVELS]
x = np.arange(len(cases)); w = 0.38
for off, algo, col, name in [(-w / 2, "fedavg", RED, "FedAvg (drops partial updates)"),
                             (w / 2, "fedprox", BLUE, "FedProx, µ = 0.1 (keeps partial updates)")]:
    means, sds, ns = [], [], []
    for s, n, st in cases:
        v = [t["auc"] for t in (load(run_name(s, algo, st, sd), "test.json") for sd in SEEDS) if t]
        means.append(np.mean(v)); sds.append(np.std(v, ddof=1) if len(v) > 1 else 0); ns.append(len(v))
    ax.bar(x + off, means, w, yerr=sds, capsize=3, color=col, label=name, error_kw=dict(lw=1.2))
    for xi, m_, sd in zip(x + off, means, sds):
        ax.text(xi, m_ + sd + 0.003, f"{m_:.3f}", ha="center", fontsize=8)
ax.axhline(cen_auc, ls="--", color="k", label=f"Centralized, published recipe, reproduced ({cen_auc:.3f})")
ax.axhline(0.917, ls=":", color="gray", label="Centralized, published value (0.917)")
ax.set_ylim(0.75, 0.96); ax.set_xticks(x)
ax.set_xticklabels([f"{HOSP[s]}\n{n}/4 interrupted\n({100 * n // 4}%)" for s, n, _ in cases])
ax.set_ylabel("Test AUC (mean ± SD; axis starts at 0.75)")
ax.grid(axis="y", alpha=0.3)
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig4_test_auc.{ext}"), dpi=300)
plt.close(fig)

# ---------------- Figure 5 (grid) and Figure 6 (non-IID, 3/4 enlarged): validation accuracy per round
def curves(split, algo, strag):
    hs = [load(run_name(split, algo, strag, sd), "history.json") for sd in SEEDS]
    hs = [h for h in hs if h]
    a = np.array([[r["val_acc"] for r in h] for h in hs])
    return a, len(hs)

def panel(ax, split, n, strag, legend=True):
    for algo, col, name in [("fedavg", RED, "FedAvg"), ("fedprox", BLUE, "FedProx (µ = 0.1)")]:
        a, k = curves(split, algo, strag)
        r = np.arange(1, a.shape[1] + 1)
        ax.plot(r, a.mean(0), color=col, lw=1.4, label=f"{name} (n={k})")
        ax.fill_between(r, a.min(0), a.max(0), color=col, alpha=0.15, lw=0)
    ax.set_title(f"{HOSP[split]}, {lab(n)}", fontsize=10); ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=7, loc="lower right")

fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, sharey=True)
for i, s in enumerate(("iid", "noniid")):
    for j, (n, st) in enumerate(LEVELS):
        panel(axes[i, j], s, n, st, legend=False)
        axes[i, j].text(-0.02, 1.04, "abcdef"[3 * i + j], transform=axes[i, j].transAxes, fontweight="bold", fontsize=11)
        if i == 1: axes[i, j].set_xlabel("Communication round")
        if j == 0: axes[i, j].set_ylabel("Validation accuracy")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, [x.split(" (n=")[0] + " (mean of seeds; band = min to max)" for x in l], loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig5_val_accuracy_grid.{ext}"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
panel(ax, "noniid", 3, "_strag80")
ax.set_xlabel("Communication round"); ax.set_ylabel("Validation accuracy")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig6_noniid_3of4_interrupted.{ext}"), dpi=300)
plt.close(fig)
print(f"Figures 4-6 written to {OUT} (seeds {SEEDS}; centralized reference from {n_cen} seeds)")
