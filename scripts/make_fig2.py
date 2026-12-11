"""Redraws Figure 2 (study pipeline) with the labels used in the revised paper.
Boxes are sized from their measured text so labels never overflow.
Usage: python make_fig2.py OUT.png"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif"})
W, H = 116, 76
fig, ax = plt.subplots(figsize=(11.02, 7.19))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
fig.canvas.draw()
R = fig.canvas.get_renderer()
FS = 8.0
boxes = []

def text_size(t):
    bb = t.get_window_extent(renderer=R)
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return x1 - x0, y1 - y0

def box(cx, cy, text, dashed=False, fs=FS, cyl=False, padx=2.0, pady=1.6, minw=0):
    t = ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.3, zorder=3)
    tw, th = text_size(t)
    w, h = max(tw + 2 * padx, minw), th + 2 * pady
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec="black", lw=0.9, ls=(0, (4, 3)) if dashed else "-", zorder=2))
    if cyl:
        ax.add_patch(Ellipse((cx, cy + h / 2), w, 1.3, fc="white", ec="black", lw=0.9, zorder=2))
    b = dict(cx=cx, cy=cy, w=w, h=h, name=text.split("\n")[0])
    boxes.append(b)
    return b

def T(b, dx=0): return (b["cx"] + dx, b["cy"] + b["h"] / 2)
def B(b, dx=0): return (b["cx"] + dx, b["cy"] - b["h"] / 2)
def L(b, dy=0): return (b["cx"] - b["w"] / 2, b["cy"] + dy)
def Rt(b, dy=0): return (b["cx"] + b["w"] / 2, b["cy"] + dy)

def arrow(p, q, label=None, dashed=False, rad=0.0, lx=1.0, ly=0.0, ha="left"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=0.9, color="black",
                                 ls=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1, zorder=1))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=7.0, ha=ha, va="center", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6))

data = box(50, 71, "DermaMNIST (MedMNIST v2)\n7,007 train / 1,003 val / 2,005 test\n28$\\times$28 RGB, 7 diagnoses")
part = box(21, 56.5, "Partition training split into $K=4$ clients\nIID: random equal shares\nnon-IID: Dirichlet $\\alpha=0.5$ ($\\geq$300 images each)\neach client keeps 15% for local evaluation")
intr = box(59, 56.5, "Interruption schedule\n(identical for both methods)\n0, 2 or 3 of 4 clients per round\nstop after 10–90% of local batches", dashed=True)
cent = box(102, 56.5, "Centralized references\npublished recipe, full split:\n0.736 accuracy / 0.915 AUC\nmatched: clients' images,\nfederated recipe")

# client panel
px0, px1, py0, py1 = 1, 84, 34.5, 47.0
ax.add_patch(FancyBboxPatch((px0, py0), px1 - px0, py1 - py0, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="white", ec="black", lw=0.9, zorder=0))
ax.text((px0 + px1) / 2, py1 - 1.8, "Simulated clients (images never leave the client)", ha="center", va="center", fontsize=FS + 0.8)
cl = [box(px0 + 11 + i * 20, py0 + 4.6, f"Client {i + 1}\nlocal images\nResNet-18, 1 epoch", fs=7.6, padx=1.4, pady=1.1) for i in range(4)]

agg = box(42, 26.0, "Aggregation server (weights $\\propto n_k$)\nFedAvg: discards partial updates\nFedProx ($\\mu=0.1$): accepts partial updates")
val = box(32, 15.8, "Validation after every round\nselected round = highest val. AUC")
ckpt = box(72, 15.8, "Checkpoint every round\n(atomic save, resumable)", cyl=True)
test = box(32, 5.2, "Test set, once, at the selected round\naccuracy, AUC, macro-F1, balanced acc.,\nper-diagnosis and per-client metrics")
res = box(95, 5.2, "Five seeds (42–46)\npaired tests, 95% CI,\nHolm correction")

arrow(B(data, -8), T(part, 6), rad=0.1)
arrow(Rt(data), T(cent), "whole training split", rad=-0.3, lx=3, ly=2)
arrow(B(part), (part["cx"], py1), "client indices")
arrow(B(intr), (intr["cx"], py1), "each round", dashed=True)
arrow((24, py0), T(agg, -10), "local weights $w_k^{t+1}$", lx=1.2, ly=0.6)
arrow(T(agg, 12), (66, py0), "global model $w^{t+1}$", dashed=True, lx=1.2, ly=-0.4)
arrow(B(agg, -10), T(val, 0))
arrow(Rt(val), L(ckpt), "every round", lx=-3.5, ly=1.6)
arrow(B(val), T(test), "after round 100")
arrow(Rt(test), L(res))
arrow(B(cent), T(res, 7), "reference")

# overlap check
ov = []
for i, a in enumerate(boxes):
    for b in boxes[i + 1:]:
        if abs(a["cx"] - b["cx"]) * 2 < a["w"] + b["w"] and abs(a["cy"] - b["cy"]) * 2 < a["h"] + b["h"]:
            ov.append((a["name"], b["name"]))
for b in boxes:
    if b["cx"] - b["w"] / 2 < 0 or b["cx"] + b["w"] / 2 > W:
        ov.append((b["name"], "canvas edge"))
for b in cl:
    if b["cx"] - b["w"] / 2 < px0 or b["cx"] + b["w"] / 2 > px1:
        ov.append((b["name"], "panel edge"))
print("overlaps:", ov)
for b in boxes: print(round(b["w"],1), round(b["h"],1), b["name"][:30])
fig.savefig(sys.argv[1], dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
print("saved", sys.argv[1])
