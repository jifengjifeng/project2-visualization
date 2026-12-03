"""Task #4 extension 鈥?replay the saved training states as a short animation.

The three-class soft-max classifier saved in ``data/learning_states.npz`` was
trained on standardised petal length / petal width.  For every epoch we can
rebuild its predicted regions without retraining and watch the boundaries
move.  This script produces

    outputs/learning_progress.png   six snapshots side by side
    outputs/learning_animation.gif  all 301 epochs
    outputs/accuracy_history.png    train / validation accuracy per epoch

Run:  python extension.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, CLASS_COLORS, SPECIES

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# --- rebuild exactly the split / scaler / grid used by main.py ---------------
iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                              stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])

xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
grid_raw = np.c_[xx.ravel(), yy.ravel()]
grid_std = scaler.transform(grid_raw)          # the states expect standardised input
shape = xx.shape

states = np.load("data/learning_states.npz")
weights, biases = states["weights"], states["biases"]
history = np.genfromtxt("data/learning_history.csv", delimiter=",", names=True)
n_epochs = weights.shape[0] - 1
print("epochs:", n_epochs)

# --- 1. six snapshots --------------------------------------------------------
picks = [0, 5, 20, 60, 150, n_epochs]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
for ax, e in zip(axes.ravel(), picks):
    draw_frame(ax, (weights[e], biases[e]), grid_raw, grid_std, shape, X, y)
    tr = history["train_accuracy"][e] * 100
    va = history["val_accuracy"][e] * 100
    ax.set_title(f"epoch {e}   train {tr:.1f}%   val {va:.1f}%", fontsize=10)

fig.suptitle("Saved soft-max states replayed on standardised petal features",
             fontsize=13)
fig.savefig(OUT / "learning_progress.png", dpi=150)
plt.close(fig)

# --- 2. animation over all epochs -------------------------------------------
step = max(1, n_epochs // 60)                  # keep the GIF small
frames = []
for e in range(0, n_epochs + 1, step):
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    draw_frame(ax, (weights[e], biases[e]), grid_raw, grid_std, shape, X, y)
    ax.set_title(f"epoch {e}   val {history['val_accuracy'][e]*100:.1f}%",
                 fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.savefig(OUT / "_frame.png", dpi=90)
    plt.close(fig)
    frames.append(Image.open(OUT / "_frame.png").convert("P", palette=Image.ADAPTIVE))

frames[0].save(OUT / "learning_animation.gif", save_all=True,
               append_images=frames[1:], duration=120, loop=0)
(OUT / "_frame.png").unlink(missing_ok=True)
print("frames:", len(frames))

# --- 3. accuracy history -----------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.plot(history["epoch"], history["train_accuracy"] * 100, label="train", lw=1.6)
ax.plot(history["epoch"], history["val_accuracy"] * 100, label="validation",
        lw=1.6, ls="--")
ax.set_xlabel("epoch")
ax.set_ylabel("accuracy (%)")
ax.set_ylim(20, 102)
ax.grid(alpha=0.3)
ax.legend()
ax.set_title("Accuracy of the saved soft-max classifier")
fig.savefig(OUT / "accuracy_history.png", dpi=150)
plt.close(fig)

print("saved learning_progress.png, learning_animation.gif, accuracy_history.png")
