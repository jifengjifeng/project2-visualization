"""Compose the six core figures into one summary panel for the report cover."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

OUT = Path("outputs")
panels = [
    ("logistic_regions.png", "(a) Logistic regression — 2-D regions"),
    ("forest_regions.png", "(b) Random forest — 2-D regions"),
    ("logistic_probabilities.png", "(c) Logistic — class probabilities"),
    ("forest_probabilities.png", "(d) Random forest — class probabilities"),
    ("boundary_3d.png", "(e) Task 2 — decision plane"),
    ("probability_3d.png", "(f) Task 3 — P(virginica) lattice"),
]

fig = plt.figure(figsize=(15, 12))
for i, (name, title) in enumerate(panels):
    ax = fig.add_subplot(3, 2, i + 1)
    ax.imshow(mpimg.imread(OUT / name))
    ax.set_title(title, fontsize=12)
    ax.axis("off")

fig.suptitle("Project 2 — classifier visualisation on Iris", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "summary_panel.png", dpi=130)
print("saved outputs/summary_panel.png")
