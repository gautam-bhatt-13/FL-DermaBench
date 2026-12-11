"""Figure 3: one DermaMNIST training image per diagnosis (first image of each class in the official training split).
Usage: python make_fig3.py DERMAMNIST_NPZ OUT.png"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9})
d = np.load(sys.argv[1]); x, y = d["train_images"], d["train_labels"].ravel()
NAMES = ["Actinic keratosis\n(akiec)", "Basal cell carcinoma\n(bcc)", "Benign keratosis-like\n(bkl)", "Dermatofibroma\n(df)",
         "Melanoma\n(mel)", "Melanocytic nevus\n(nv)", "Vascular lesion\n(vasc)"]
fig, axes = plt.subplots(1, 7, figsize=(10, 1.95))
for c, ax in enumerate(axes):
    ax.imshow(x[np.where(y == c)[0][0]], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(NAMES[c], fontsize=8.5)
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[2], dpi=300, bbox_inches="tight", facecolor="white"); print("saved", sys.argv[2])
