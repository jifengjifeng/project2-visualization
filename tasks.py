"""Project 2 — classifier visualisation tasks.

Every function only draws; fitting happens in ``main.py``.  The colour palette
and axis labels are shared so that the six core figures can be compared
directly in the report.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# One colour per Iris species, reused by every panel of the project.
CLASS_COLORS = ("#e45756", "#54a24b", "#4c78a8")          # setosa, versicolor, virginica
SPECIES = ("setosa", "versicolor", "virginica")

# Petal measurements are the two features of Task #1 (Iris columns 2 and 3).
XLABEL_2D = "Petal length $x_3$ (cm)"
YLABEL_2D = "Petal width $x_4$ (cm)"


def _label_2d(ax):
    """Attach the shared 2-D axis labels and limits."""
    ax.set_xlabel(XLABEL_2D)
    ax.set_ylabel(YLABEL_2D)


# ---------------------------------------------------------------------------
# Task #1, slides 43–46 — 2-D decision regions
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Fill the plane with the predicted class and overlay the 150 flowers.

    Parameters
    ----------
    ax : matplotlib Axes
    xx, yy : 2-D arrays — the probe mesh (petal length, petal width) in cm.
    region : 2-D array of predicted labels on that mesh.
    X : (150, 2) measured petal length / width.
    y : (150,) measured species, encoded as 0/1/2.
    """
    # Translucent version of the three species colours, so the scatter stays visible.
    fill = ListedColormap([c + "66" for c in CLASS_COLORS])
    # levels cut between the integer labels: -0.5 | 0.5 | 1.5 | 2.5
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], cmap=fill)

    for k, (name, colour) in enumerate(zip(SPECIES, CLASS_COLORS)):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], s=24, c=colour,
                   edgecolors="white", linewidths=0.6, label=name, zorder=3)

    _label_2d(ax)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_title("Predicted regions vs. measured flowers")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)


# ---------------------------------------------------------------------------
# Task #1, slides 47–49 — one probability map per species
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw P(class) for each species with one shared 0–1 colour scale.

    Parameters
    ----------
    axes : sequence of three Axes
    probabilities : (ny, nx, n_classes) predicted probabilities on the mesh.
    class_names : names in the model's ``classes_`` order.
    """
    levels = np.linspace(0.0, 1.0, 11)                 # 0, 0.1, ..., 1.0
    mesh = None
    for i, (ax, name) in enumerate(zip(axes, class_names)):
        # vmin/vmax pin every panel to the same 0–1 scale.
        mesh = ax.contourf(xx, yy, probabilities[:, :, i], levels=levels,
                           cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"P({name})", fontsize=10)
        _label_2d(ax)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())

    # One colourbar for the three panels: the scale is identical by construction.
    cbar = axes[0].figure.colorbar(mesh, ax=list(axes), shrink=0.85, ticks=levels)
    cbar.set_label("predicted probability")


# ---------------------------------------------------------------------------
# Task #2, slides 50–52 — linear decision plane in 3-D
# ---------------------------------------------------------------------------
def plot_boundary_3d(ax, model, X, y):
    """Show the 100 non-setosa flowers and the plane where P(virginica) = 0.5.

    The binary model is fitted in raw centimetres on
    ``[sepal width x2, petal length x3, petal width x4]``, so the boundary is

        w0*x2 + w1*x3 + w2*x4 + b = 0

    and it is plotted as ``x4`` solved from the other two axes.
    """
    w = model.coef_[0]
    b = float(model.intercept_[0])

    # Probe grid on the two "input" axes of the plane.
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 25)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 25)
    g2, g3 = np.meshgrid(x2, x3)
    g4 = -(w[0] * g2 + w[1] * g3 + b) / w[2]      # solve for petal width

    # The plane is infinite; keep only the part inside the measured petal-width
    # range so the sheet reads as a surface inside the data box.
    z_lo, z_hi = X[:, 2].min() - 0.1, X[:, 2].max() + 0.1
    g4_visible = np.where((g4 >= z_lo) & (g4 <= z_hi), g4, np.nan)
    ax.plot_surface(g2, g3, g4_visible, color="#4c78a8", alpha=0.45,
                    edgecolor="none", antialiased=True)

    # Observed flowers, coloured by their true species (1 = versicolor, 2 = virginica).
    for cls, name, colour in ((1, "versicolor", CLASS_COLORS[1]),
                              (2, "virginica", CLASS_COLORS[2])):
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=16, c=colour,
                   edgecolors="k", linewidths=0.25, depthshade=False,
                   label=f"{name} (n={mask.sum()})")

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_title("Decision plane $P(\\mathrm{virginica}) = 0.5$")
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left", fontsize=8)
    # Clip the z-axis to the measured petal widths so the plane is not drawn
    # far outside the data range (the plane itself is infinite).
    ax.set_zlim(X[:, 2].min() - 0.1, X[:, 2].max() + 0.1)


# ---------------------------------------------------------------------------
# Task #3, slide 53 — probability through the 3-D feature space
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """Colour a 3-D probe lattice by P(virginica) on a fixed 0–1 scale.

    ``model.classes_`` is ``[1, 2]``, so column 1 of ``predict_proba`` is the
    virginica probability.
    """
    n = 12
    gx = np.linspace(X[:, 0].min(), X[:, 0].max(), n)
    gy = np.linspace(X[:, 1].min(), X[:, 1].max(), n)
    gz = np.linspace(X[:, 2].min(), X[:, 2].max(), n)
    grid = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    p_virginica = model.predict_proba(grid)[:, 1]

    sc = ax.scatter(grid[:, 0], grid[:, 1], grid[:, 2], c=p_virginica,
                    cmap="viridis", vmin=0.0, vmax=1.0, s=9, alpha=0.55,
                    depthshade=False)
    ax.figure.colorbar(sc, ax=ax, shrink=0.7, pad=0.09,
                       label="P(virginica)")

    # A few measured flowers for spatial reference.
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=10, c="white",
               edgecolors="k", linewidths=0.2, depthshade=False, alpha=0.8)

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_title("P(virginica) on a 12×12×12 probe lattice")


# ---------------------------------------------------------------------------
# Task #4, slides 54–57 — optional hook for the saved-state replay
# ---------------------------------------------------------------------------
def draw_frame(ax, state, grid_raw, grid_std, shape, X, y):
    """Draw one epoch of the saved soft-max classifier.

    ``state`` is ``(W, b)`` with ``W`` of shape (2, 3) — two standardised petal
    features feeding three class scores — and ``b`` of shape (3,).

    ``grid_raw`` holds the probe mesh in centimetres (used for the axes) and
    ``grid_std`` the same points after standardisation (the model's input), so
    the coloured regions and the measured flowers share one coordinate system.
    ``shape`` is the mesh shape used to reshape the predicted labels.
    """
    weights, biases = state
    logits = grid_std @ weights + biases          # (n_points, 2) @ (2, 3) -> (n_points, 3)
    labels = logits.argmax(axis=1).reshape(shape)

    fill = ListedColormap([c + "66" for c in CLASS_COLORS])
    ax.contourf(grid_raw[:, 0].reshape(shape), grid_raw[:, 1].reshape(shape),
                labels, levels=[-0.5, 0.5, 1.5, 2.5], cmap=fill)

    for k, (name, colour) in enumerate(zip(SPECIES, CLASS_COLORS)):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], s=18, c=colour,
                   edgecolors="white", linewidths=0.4, label=name)
    _label_2d(ax)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
