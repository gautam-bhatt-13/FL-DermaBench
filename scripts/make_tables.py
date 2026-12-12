"""Generates every results table of the paper as LaTeX from runs_full.csv (written by notebook Step 8).
Usage: python make_tables.py RUNS_FULL_CSV OUT_DIR SEEDS(comma-separated)
All statistics use exactly the given seeds; a configuration missing a seed is reported with its n."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

CSV, OUT = sys.argv[1], sys.argv[2]
SEEDS = [int(x) for x in sys.argv[3].split(",")]
os.makedirs(OUT, exist_ok=True)
r = pd.read_csv(CSV, dtype=str)
for c in ["acc", "auc", "macro_f1", "bal_acc", "mel_recall", "mel_precision", "mel_specificity", "mel_f1", "mel_pr_auc",
          "mel_auc", "mel_predicted", "site_acc_gap", "site_bal_acc_min", "site_bal_acc_gap", "site_macro_f1_min", "site_macro_f1_gap"]:
    if c in r:
        r[c] = pd.to_numeric(r[c], errors="coerce")
r["seed"] = r["seed"].astype(int)
r = r[r.seed.isin(SEEDS)]
REC = {"iid": "aug_pre_bal", "noniid": "aug_pre_reg"}
LV = {"0": "0/4 (0\\%)", "2": "2/4 (50\\%)", "3": "3/4 (75\\%)"}
SP = {"iid": "IID", "noniid": "Non-IID"}
NS = len(SEEDS)
notes = []

def fed(split, algo, n, partial=None, mu="0.1", alpha=0.5):
    partial = partial or ("discard" if algo == "fedavg" else "accept")
    d = r[(r.kind == "federated") & (r.K == "4") & (r.split == split) & (r.recipe == REC[split]) & (r.algo == algo)
          & (r.partial == partial) & (r.interrupted == str(n))]
    if algo == "fedprox":
        d = d[d.mu == mu]
    if split == "noniid":
        d = d[pd.to_numeric(d.alpha, errors="coerce") == alpha]
    return d

def central():
    return r[(r.kind == "central_published") & (r.recipe == "benchmark")]

def matched(split):
    return r[(r.kind == "central_matched") & (r.split == split) & (r.recipe == REC[split]) & (r.K == "4")]

def ms(d, col, nd=3, show_n=True):
    x = d[col].dropna()
    if len(x) == 0:
        return "--"
    s = f"{x.mean():.{nd}f}$\\pm${x.std(ddof=1):.{nd}f}" if len(x) > 1 else f"{x.mean():.{nd}f}"
    if show_n and len(x) != NS:
        s += f" ($n$={len(x)})"
    return s

def paired(a, b, col):
    """b - a, paired by seed"""
    a = a.set_index("seed")[col]; b = b.set_index("seed")[col]
    common = sorted(set(a.dropna().index) & set(b.dropna().index))
    return (b[common] - a[common]).values, common

def diff_stats(d):
    d = np.asarray(d, float); n = len(d)
    out = dict(n=n, mean=d.mean() if n else np.nan, sd=d.std(ddof=1) if n > 1 else np.nan, lo=np.nan, hi=np.nan, p=np.nan, dz=np.nan)
    if n >= 2:
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        out.update(lo=d.mean() - h, hi=d.mean() + h)
        if d.std(ddof=1) > 0:
            out.update(p=stats.ttest_1samp(d, 0).pvalue, dz=d.mean() / d.std(ddof=1))
    return out

def holm(ps):
    ps = np.asarray(ps, float); out = np.full_like(ps, np.nan); ok = ~np.isnan(ps); m = ok.sum()
    if m:
        o = np.argsort(ps[ok]); adj = np.empty(m)
        adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * ps[ok][o])); out[ok] = adj
    return out

def fp(p):
    return "--" if np.isnan(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")

def fci(st, nd=3):
    if np.isnan(st["lo"]):
        return f"{st['mean']:+.{nd}f}"
    return f"{st['mean']:+.{nd}f} [{st['lo']:+.{nd}f}, {st['hi']:+.{nd}f}]"

def write(name, body):
    open(os.path.join(OUT, name), "w", encoding="utf8").write(body)

def table(label, caption, colspec, header, rows, resize=True, star=False):
    t = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if resize:
        t.append("\\resizebox{\\textwidth}{!}{%")
    t += [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    t += [row if row.startswith("\\") else row + " \\\\" for row in rows]
    t += ["\\bottomrule", "\\end{tabular}" + ("}" if resize else ""), "\\end{table}", ""]
    return "\n".join(t)

SETTINGS = [(s, n) for s in ("iid", "noniid") for n in ("0", "2", "3")]
seedtxt = {3: "three", 5: "five", 10: "ten"}.get(NS, str(NS))

# ---------------- Table 3: discrimination
rows = [f"Central & -- & ResNet-18 & {ms(central(), 'acc')} & {ms(central(), 'auc')} & {ms(central(), 'macro_f1')}"]
for s, n in SETTINGS:
    A, P = fed(s, "fedavg", n), fed(s, "fedprox", n)
    best = "fedprox" if P.auc.mean() > A.auc.mean() else "fedavg"
    for algo, d in (("fedavg", A), ("fedprox", P)):
        auc = ms(d, "auc"); auc = f"\\textbf{{{auc}}}" if algo == best else auc
        rows.append(f"{SP[s]} & {LV[n]} & {'FedAvg' if algo == 'fedavg' else 'FedProx'} & {ms(d, 'acc')} & {auc} & {ms(d, 'macro_f1')}")
write("tab3_discrimination.tex", table("tab:3", f"Test discrimination across {seedtxt} seeds (mean $\\pm$ standard deviation). Both methods used four simulated clients, with $\\mu=0.1$ for FedProx. Interrupted = clients interrupted per round. Bold AUC entries identify the higher mean within each pair.",
      "lllrrr", "Partition & Interrupted & Method & Accuracy & AUC & Macro-F1", rows))

# ---------------- Table 4: class / diagnosis / client
rows = [f"Central & -- & ResNet-18 & {ms(central(), 'bal_acc')} & {ms(central(), 'mel_recall')} & -- & --"]
for s, n in SETTINGS:
    for algo in ("fedavg", "fedprox"):
        d = fed(s, algo, n)
        rows.append(f"{SP[s]} & {LV[n]} & {'FedAvg' if algo == 'fedavg' else 'FedProx'} & {ms(d, 'bal_acc')} & {ms(d, 'mel_recall')} & {ms(d, 'site_acc_gap')} & {ms(d, 'site_bal_acc_min')}")
write("tab4_class_client.tex", table("tab:4", f"Outcomes by class, diagnosis and client ({seedtxt}-seed mean $\\pm$ standard deviation). Client gap: maximum minus minimum accuracy on the clients' own held-out images (smaller means more similar). Worst-client bal.\\ acc.: lowest site-level balanced accuracy, which, unlike raw site accuracy, is not dominated by each site's class prevalence.",
      "lllrrrr", "Partition & Interrupted & Method & Balanced acc. & Melanoma recall & Client gap & Worst-client bal.\\ acc.", rows))

# ---------------- Table 5: paired FedProx - FedAvg with CI, Holm p
res = {m: [] for m in ("acc", "auc", "bal_acc")}
for s, n in SETTINGS:
    for m in res:
        d, _ = paired(fed(s, "fedavg", n), fed(s, "fedprox", n), m); res[m].append(diff_stats(d))
for m in res:
    for st, h in zip(res[m], holm([x["p"] for x in res[m]])):
        st["holm"] = h
rows = []
for i, (s, n) in enumerate(SETTINGS):
    a, u, b = res["acc"][i], res["auc"][i], res["bal_acc"][i]
    rows.append(f"{SP[s]} & {LV[n]} & {a['mean']:+.3f}$\\pm${a['sd']:.3f} & {fci(u)} & {u['dz']:.2f} & {fp(u['holm'])} & {fci(b)} & {fp(b['holm'])}")
write("tab5_paired.tex", table("tab:5", f"Paired differences, FedProx minus FedAvg, for matched seeds and settings ({seedtxt} seeds). Brackets: 95\\% confidence interval of the mean paired difference; $d_z$: mean difference divided by the standard deviation of the differences; $p_{{\\mathrm{{Holm}}}}$: paired t-test p-value, Holm-adjusted across the six settings.",
      "llrrrrrr", "Partition & Interrupted & $\\Delta$ Accuracy & $\\Delta$ AUC [95\\% CI] & $d_z$ & $p_{\\mathrm{Holm}}$ & $\\Delta$ Balanced acc. [95\\% CI] & $p_{\\mathrm{Holm}}$", rows))
auc_stats = {(s, n): res["auc"][i] for i, (s, n) in enumerate(SETTINGS)}

# ---------------- Melanoma table (#12)
rows = [f"Central (published recipe) & {ms(central(), 'mel_recall')} & {ms(central(), 'mel_precision')} & {ms(central(), 'mel_specificity')} & {ms(central(), 'mel_f1')} & {ms(central(), 'mel_pr_auc')} & {central().mel_predicted.mean():.0f}"]
for s, n in SETTINGS:
    for algo in ("fedavg", "fedprox"):
        d = fed(s, algo, n)
        rows.append(f"{SP[s]} {LV[n]} {'FedAvg' if algo == 'fedavg' else 'FedProx'} & {ms(d, 'mel_recall')} & {ms(d, 'mel_precision')} & {ms(d, 'mel_specificity')} & {ms(d, 'mel_f1')} & {ms(d, 'mel_pr_auc')} & {d.mel_predicted.mean():.0f}")
write("tab_melanoma.tex", table("tab:melanoma", f"Melanoma as the positive class ({seedtxt}-seed mean $\\pm$ SD; 223 melanomas among 2,005 test images). Precision (positive predictive value) is undefined for a seed whose model never predicts melanoma; such seeds are excluded and $n$ is shown. Predicted: mean number of test images labelled melanoma.",
      "lrrrrrr", "Configuration & Recall & Precision & Specificity & F1 & PR-AUC & Predicted", rows))

# ---------------- Supplementary per-class table (#13)
pc_path = os.path.join(os.path.dirname(CSV), "per_class.csv")
pc = pd.read_csv(pc_path, dtype=str)
for c in ["precision", "recall", "f1", "auc"]:
    pc[c] = pd.to_numeric(pc[c], errors="coerce")
pc["seed"] = pc.seed.astype(int); pc = pc[pc.seed.isin(SEEDS)]
CLS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
PRINC = [("Central", None), ("IID 0/4 FedAvg", ("iid", "fedavg", "0")), ("IID 0/4 FedProx", ("iid", "fedprox", "0")),
         ("Non-IID 0/4 FedAvg", ("noniid", "fedavg", "0")), ("Non-IID 0/4 FedProx", ("noniid", "fedprox", "0")),
         ("Non-IID 3/4 FedAvg", ("noniid", "fedavg", "3")), ("Non-IID 3/4 FedProx", ("noniid", "fedprox", "3"))]
rows = []
for metric, name in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("auc", "One-vs-rest AUC")]:
    rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{name}}}}} \\\\")
    for lab, key in PRINC:
        runs = central().run if key is None else fed(*key).run
        g = pc[pc.run.isin(set(runs))]
        cells = []
        for k in CLS:
            x = g[g["class"] == k][metric].dropna()
            cells.append(f"{x.mean():.2f}" if len(x) else "--")
        rows.append(f"{lab} & " + " & ".join(cells))
    rows.append("\\midrule") if metric != "auc" else None
write("tab_perclass.tex", table("tab:perclass", f"Supplementary: per-diagnosis precision, recall, F1 and one-vs-rest AUC on the test set for the principal configurations (mean over {seedtxt} seeds; standard deviations in the released per\\_class\\_summary.csv). -- : undefined because the class was never predicted.",
      "lrrrrrrr", "Configuration & akiec & bcc & bkl & df & mel & nv & vasc", rows, resize=False))

# ---------------- Factorial (#1)
fac_rows, eff_rows, eff_all = [], [], []
for s in ("noniid", "iid"):
    for n in ("2", "3"):
        cells = {"SD": fed(s, "fedavg", n, "discard"), "SA": fed(s, "fedavg", n, "accept"),
                 "PD": fed(s, "fedprox", n, "discard"), "PA": fed(s, "fedprox", n, "accept")}
        if any(len(c) == 0 for c in cells.values()):
            notes.append(f"factorial {s} {n}/4 incomplete: " + ", ".join(f"{k}={len(v)}" for k, v in cells.items()))
            continue
        fac_rows.append(f"{SP[s]} & {LV[n]} & " + " & ".join(ms(cells[k], 'auc') for k in ("SD", "SA", "PD", "PA")))
        idx = sorted(set.intersection(*[set(c.seed) for c in cells.values()]))
        v = {k: c.set_index("seed").loc[idx] for k, c in cells.items()}
        for m in ("auc", "bal_acc"):
            SD, SA, PD, PA = (v[k][m].values for k in ("SD", "SA", "PD", "PA"))
            effs = [diff_stats(((PD - SD) + (PA - SA)) / 2), diff_stats(((SA - SD) + (PA - PD)) / 2), diff_stats((PA - PD) - (SA - SD))]
            eff_all.append((s, n, m, effs, len(idx)))
# Holm across the 3 effects x settings, per metric
for m in ("auc", "bal_acc"):
    group = [e for e in eff_all if e[2] == m]
    ps = [st["p"] for e in group for st in e[3]]
    hs = iter(holm(ps))
    for e in group:
        for st in e[3]:
            st["holm"] = next(hs)
for s, n, m, effs, k in eff_all:
    if m == "auc":
        eff_rows.append(f"{SP[s]} & {LV[n]} & " + " & ".join(f"{fci(st)} ({fp(st['holm'])})" for st in effs) + (f" & {k}" if True else ""))
if fac_rows:
    write("tab_factorial.tex",
          table("tab:factorial", f"Factorial ablation: test AUC (mean $\\pm$ SD over {seedtxt} seeds) for the four combinations of local objective and interrupted-update policy. Standard = cross-entropy (FedAvg objective); Proximal = cross-entropy plus $\\frac{{\\mu}}{{2}}\\lVert w-w^t\\rVert^2$, $\\mu=0.1$. Drop/Keep = discard or accept the partial updates of interrupted clients. Standard+Drop is the original FedAvg configuration and Proximal+Keep the original FedProx configuration; all four cells face identical interruptions.",
                "llrrrr", "Partition & Interrupted & Standard+Drop & Standard+Keep & Proximal+Drop & Proximal+Keep", fac_rows)
          + table("tab:factorial-effects", f"Factorial effects on test AUC, estimated per seed and summarised as mean [95\\% CI] (Holm-adjusted p). Proximal effect: average gain from the proximal term over both update policies; keep-partial effect: average gain from accepting partial updates over both objectives; interaction: whether the gain from one depends on the other.",
                  "llrrrr", "Partition & Interrupted & Proximal-term effect & Keep-partial effect & Interaction & Seeds", eff_rows))

# ---------------- Matched centralized (#2)
mrows, mdiff = [], []
for s in ("iid", "noniid"):
    M = matched(s)
    if len(M) == 0:
        notes.append(f"matched {s}: no runs"); continue
    for lab, d in [("Central, published recipe (full split)", central()), ("Central, matched recipe and data", M),
                   ("FedAvg, 0/4 interrupted", fed(s, "fedavg", "0")), ("FedProx, 0/4 interrupted", fed(s, "fedprox", "0"))]:
        mrows.append(f"{SP[s]} & {lab} & {ms(d, 'acc')} & {ms(d, 'auc')} & {ms(d, 'bal_acc')} & {ms(d, 'mel_recall')} & {ms(d, 'mel_precision')}")
    for algo in ("fedavg", "fedprox"):
        for m in ("auc", "bal_acc", "mel_recall"):
            d, idx = paired(M, fed(s, algo, "0"), m)
            mdiff.append((s, algo, m, diff_stats(d)))
    mrows.append("\\midrule") if s == "iid" else None
if mrows:
    ps = holm([x[3]["p"] for x in mdiff])
    drows = []
    for (s, algo, m, st), h in zip(mdiff, ps):
        st["holm"] = h
    for s in ("iid", "noniid"):
        for algo in ("fedavg", "fedprox"):
            cells = [st for (s2, a2, m, st) in mdiff if s2 == s and a2 == algo]
            if cells:
                drows.append(f"{SP[s]} & {'FedAvg' if algo == 'fedavg' else 'FedProx'} $-$ matched & " + " & ".join(f"{fci(st)} ({fp(st['holm'])})" for st in cells))
    write("tab_matched.tex",
          table("tab:matched", f"Matched centralized baseline ({seedtxt}-seed mean $\\pm$ SD). The matched model is trained centrally on exactly the images the four clients train on (85\\% of the training split), with the same initialization, augmentation, regularization, class-balancing rule, optimizer, batch size and learning-rate schedule as the federated runs of that partition, for 100 epochs (the same data exposure as 100 rounds of one local epoch). The published-recipe model is shown as a separate reference.",
                "llrrrrr", "Partition & Model & Accuracy & AUC & Balanced acc. & Melanoma recall & Melanoma precision", mrows)
          + table("tab:matched-diff", "Federated minus matched centralized, paired by seed (no interruptions): mean [95\\% CI] (Holm-adjusted p across the twelve comparisons).",
                  "llrrr", "Partition & Comparison & $\\Delta$ AUC & $\\Delta$ Balanced acc. & $\\Delta$ Melanoma recall", drows))

# ---------------- mu sensitivity (#9)
murows = []
for n in ("3",):
    line = []
    for mu in ("0", "0.001", "0.01", "0.1", "1.0"):
        d = fed("noniid", "fedavg", n, "accept") if mu == "0" else fed("noniid", "fedprox", n, "accept", mu=mu)
        line.append((mu, d))
    if all(len(d) == 0 for _, d in line[1:4:2]):
        continue
    for m, name in (("auc", "AUC"), ("bal_acc", "Balanced acc."), ("mel_recall", "Melanoma recall")):
        murows.append(f"{LV[n]} & {name} & " + " & ".join(ms(d, m) if len(d) else "--" for _, d in line))
    murows.append("\\midrule") if n == "3" else None
if murows and murows[-1] == "\\midrule":
    murows.pop()
if any("--" not in r_ for r_ in murows):
    write("tab_mu.tex", table("tab:mu", f"FedProx sensitivity to $\\mu$ under the non-IID partition with 3 of 4 clients interrupted per round (mean $\\pm$ SD over five seeds; partial updates kept). $\\mu=0$ is the standard objective with partial updates kept (the Standard+Keep cell of Table~\\ref{{tab:factorial}}); $\\mu=0.1$ is the main configuration.",
          "llrrrrr", "Interrupted & Metric & $\\mu=0$ & $\\mu=0.001$ & $\\mu=0.01$ & $\\mu=0.1$ & $\\mu=1$", murows))

# ---------------- Dirichlet alpha sweep (#7)
arows = []
for n in ("0", "3"):
    for a in (0.1, 0.5, 1.0, 10.0):
        for algo in ("fedavg", "fedprox"):
            d = fed("noniid", algo, n, alpha=a)
            d = d[d.seed.isin([42, 43, 44])]
            if len(d) == 0:
                continue
            arows.append(f"{a:g} & {LV[n]} & {'FedAvg' if algo == 'fedavg' else 'FedProx'} & {ms(d, 'acc', show_n=False)} & {ms(d, 'auc', show_n=False)} & {ms(d, 'bal_acc', show_n=False)} & {ms(d, 'mel_recall', show_n=False)} & {ms(d, 'site_bal_acc_min', show_n=False)}")
    if n == "0" and arows:
        arows.append("\\midrule")
if arows and arows[-1] == "\\midrule":
    arows.pop()
if any(r_.startswith(("0.1", "1 ", "10 ")) for r_ in arows):
    write("tab_alpha.tex", table("tab:alpha", f"Heterogeneity sweep: non-IID partitions drawn with Dirichlet concentration $\\alpha$ (smaller = more label skew; $\\alpha=0.5$ is the main setting). Mean $\\pm$ SD over seeds 42--44 for every $\\alpha$ (including $\\alpha=0.5$, so all rows use the same three seeds).",
          "lllrrrrr", "$\\alpha$ & Interrupted & Method & Accuracy & AUC & Balanced acc. & Melanoma recall & Worst-client bal.\\ acc.", arows))

# ---------------- Second review: SCAFFOLD / FedNova (K=4) and number of clients (K=4, 8, 16)
NAME = {"fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD", "fednova": "FedNova", "keep": "Standard+Keep"}

def fedK(split, algo, K, n, partial=None):
    if algo == "keep":
        algo, partial = "fedavg", "accept"
    partial = partial or ("discard" if algo == "fedavg" else "accept")
    d = r[(r.kind == "federated") & (r.K == str(K)) & (r.split == split) & (r.recipe == REC[split]) & (r.algo == algo)
          & (r.partial == partial) & (r.interrupted == str(n))]
    if algo == "fedprox":
        d = d[d.mu == "0.1"]
    if split == "noniid":
        d = d[pd.to_numeric(d.alpha, errors="coerce") == 0.5]
    return d

def lvk(n, K):
    return f"{n}/{K} ({round(100 * int(n) / K)}\\%)"

if len(r[r.algo.isin(["scaffold", "fednova"])]):
    brows, drows, keys = [], [], []
    methods = ("fedavg", "fedprox", "keep", "scaffold", "fednova")
    for s_ in ("noniid", "iid"):
        for n in ("0", "2", "3"):
            for m, mname in (("auc", "AUC"), ("bal_acc", "Bal.\\ acc.")):
                cells = []
                for a in methods:
                    d = fedK(s_, a, 4, n)
                    cells.append("$=$FedAvg" if (a == "keep" and n == "0") else (ms(d, m) if len(d) else "--"))
                brows.append(f"{SP[s_]} & {LV[n]} & {mname} & " + " & ".join(cells))
            for a in ("scaffold", "fednova"):
                for ref in ("fedprox", "keep"):
                    if ref == "keep" and n == "0":
                        ref = "fedavg"
                    A, B = fedK(s_, ref, 4, n), fedK(s_, a, 4, n)
                    if len(A) and len(B):
                        keys.append((s_, n, a, ref, diff_stats(paired(A, B, "auc")[0]), diff_stats(paired(A, B, "bal_acc")[0])))
        brows.append("\\midrule")
    brows.pop()
    pa = holm([k[4]["p"] for k in keys]); pb = holm([k[5]["p"] for k in keys])
    for (s_, n, a, ref, sa, sb), qa, qb in zip(keys, pa, pb):
        drows.append(f"{SP[s_]} & {LV[n]} & {NAME[a]} $-$ {NAME[ref]} & {fci(sa)} & {fp(qa)} & {fci(sb)} & {fp(qb)} & {sa['n']}")
    write("tab_baselines.tex",
          table("tab:baselines", f"SCAFFOLD and FedNova compared with FedAvg, FedProx and the standard objective with partial updates kept (Standard+Keep), $K=4$ clients (test metrics, mean $\\pm$ SD over seeds). SCAFFOLD, FedNova, FedProx and Standard+Keep accept partial updates; FedAvg discards them. With no interruptions Standard+Keep is identical to FedAvg.",
                "lllrrrrr", "Partition & Interrupted & Metric & FedAvg & FedProx & Standard+Keep & SCAFFOLD & FedNova", brows))
    write("tab_baselines_diff.tex",
          table("tab:baselines-diff", f"Paired differences for SCAFFOLD and FedNova against FedProx and against the standard objective with partial updates kept (FedAvg when nothing is interrupted): mean [95\\% CI], with Holm-adjusted p across the {len(keys)} comparisons of each metric.",
                  "llllrlrr", "Partition & Interrupted & Comparison & $\\Delta$ AUC & $p_{\\mathrm{Holm}}$ & $\\Delta$ Balanced acc. & $p_{\\mathrm{Holm}}$ & Seeds", drows))
    for (s_, n, a, ref, sa, sb), qa in zip(keys, pa):
        notes.append(f"baseline {s_} {n}/4 {a}-{ref}: dAUC {sa['mean']:+.3f} [{sa['lo']:+.3f},{sa['hi']:+.3f}] pHolm {qa:.3f} dBA {sb['mean']:+.3f}")

if len(r[(r.kind == "federated") & r.K.isin(["8", "16"])]):
    LVLS = {4: ("0", "2", "3"), 8: ("0", "4", "6"), 16: ("0", "8", "12")}
    krows, kst = [], []
    for K in (4, 8, 16):
        for n in LVLS[K]:
            A, P, Kp = fedK("noniid", "fedavg", K, n), fedK("noniid", "fedprox", K, n), fedK("noniid", "keep", K, n)
            st = diff_stats(paired(A, P, "auc")[0]) if len(A) and len(P) else None
            kst.append(st)
            krows.append([K, n, A, P, Kp, st])
    q = holm([k["p"] if k else np.nan for k in kst])
    rows_ = []
    for (K, n, A, P, Kp, st), qq in zip(krows, q):
        keep = ms(Kp, "auc") if (len(Kp) and n != "0" and n == LVLS[K][2]) else "--"
        rows_.append(f"{K} & {lvk(n, K)} & {ms(A, 'auc')} & {ms(P, 'auc')} & {fci(st) if st else '--'} & {fp(qq)} & {keep} & {ms(A, 'bal_acc')} & {ms(P, 'bal_acc')}")
        if K != 16 and n == LVLS[K][2]:
            rows_.append("\\midrule")
        if st:
            notes.append(f"K{K} {n}: FedAvg {A.auc.mean():.3f} FedProx {P.auc.mean():.3f} d {st['mean']:+.3f} [{st['lo']:+.3f},{st['hi']:+.3f}] pHolm {qq:.3f} keep {Kp.auc.mean() if len(Kp) else float('nan'):.3f} BA {A.bal_acc.mean():.3f}/{P.bal_acc.mean():.3f} n={st['n']}")
    write("tab_kscale.tex", table("tab:kscale", f"Number of clients: FedAvg and FedProx under the non-IID partition ($\\alpha=0.5$) with $K=4$, 8 and 16 clients and 0\\%, 50\\% or 75\\% of them interrupted per round (test metrics, mean $\\pm$ SD over seeds). $\\Delta$ AUC: FedProx $-$ FedAvg, paired by seed, mean [95\\% CI], Holm-adjusted across the nine settings. Standard+Keep: standard objective with partial updates kept, at 75\\% interrupted.",
          "rlrrlrrrr", "$K$ & Interrupted & FedAvg AUC & FedProx AUC & $\\Delta$ AUC [95\\% CI] & $p_{\\mathrm{Holm}}$ & Standard+Keep AUC & FedAvg bal.\\ acc. & FedProx bal.\\ acc.", rows_))

# ---------------- headline numbers for the text
import json
head = {"seeds": SEEDS, "auc_paired": {f"{s}_{n}": {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in st.items()} for (s, n), st in auc_stats.items()}}
json.dump(head, open(os.path.join(OUT, "headline.json"), "w"), indent=1, default=float)
print("tables written to", OUT, "| seeds", SEEDS)
for n_ in notes:
    print("NOTE:", n_)
