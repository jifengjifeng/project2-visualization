# Project 2 — Iris classifier visualisation

Matplotlib visualisations of what fitted classifiers predict on the Iris dataset.
Four required tasks plus one explained extension (replaying 300 saved training states).

The original assignment sheet is kept in [`README.assignment.md`](README.assignment.md).

## Quick start

```bash
python -m pip install -r requirements.txt
python main.py --completed     # 6 core figures -> outputs/
python extension.py            # Task 4 outputs -> outputs/
python compose_summary.py      # combined panel -> outputs/summary_panel.png
```

`main.py --completed` exits non-zero if any required plotting call is still a stub,
so a successful run is also a check that all four functions are implemented.

## Results

| Model / view | Validation accuracy | Figure |
| --- | --- | --- |
| Logistic regression (2-D) | **91.1 %** | `logistic_regions.png`, `logistic_probabilities.png` |
| Random forest (2-D) | **95.6 %** | `forest_regions.png`, `forest_probabilities.png` |
| Logistic regression (3-D, 100 non-setosa) | — | `boundary_3d.png`, `probability_3d.png` |
| Saved soft-max states (Task 4) | peak **95.6 %** @ epoch 125, final 91.1 % | `learning_progress.png`, `accuracy_history.png`, `learning_animation.gif` |

Setup shared by every figure: stratified 105 train / 45 validation split
(`random_state=42`), `StandardScaler` fitted on the training rows only, probe mesh
160 × 120 over petal length 0.6–7.3 cm and petal width −0.1–2.8 cm.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | data pipeline, model fitting, dispatch to the plotting functions (given) |
| `tasks.py` | the four required plotting functions + `draw_frame` for the extension |
| `extension.py` | Task 4: replays the saved weights, builds the frame grid, GIF and accuracy curve |
| `compose_summary.py` | assembles the six core figures into one report panel |
| `report.pdf` / `report.docx` | the written report (4 pages) |
| `data/` | Iris-derived learning states (`learning_states.npz`) and history (`learning_history.csv`) |

## What each required function does

- `plot_regions` — `contourf` of the predicted label on the probe mesh, scatter of the
  measured flowers, shared axis labels in centimetres.
- `plot_probabilities` — one panel per species, all panels pinned to a 0–1 scale with a
  single shared colorbar, so colours are comparable across panels.
- `plot_boundary_3d` — the plane `w·x + b = 0` solved for petal width,
  `x₄ = −(w₀x₂ + w₁x₃ + b)/w₂`, clipped to the measured `x₄` range; observed flowers on top.
- `plot_probability_3d` — a 12×12×12 probe lattice coloured by `P(virginica)` on a fixed
  0–1 scale (`model.classes_ = [1, 2]`, so column 1 is virginica).

## Task 4 extension

`draw_frame(ax, state, grid_raw, grid_std, shape, X, y)` rebuilds the predicted regions of a
single saved `(W, b)` pair. Two grids are passed on purpose: `grid_raw` supplies the
centimetre coordinates used for the axes, `grid_std` is the standardised input the saved
weights expect — plotting the raw points against a standardised grid would misalign the
scatter and the coloured regions.

Outputs: six snapshots (epochs 0/5/20/60/150/300), an animated GIF of the whole run and the
train/validation accuracy history. The extension makes the non-monotone behaviour visible:
validation accuracy peaks at 95.6 % in epoch 125 and then falls back to 91.1 % while training
accuracy stays at 97.1 %.

## Reproducibility notes

- Every random step is seeded (`random_state=42` in `main.py`, fixed grid limits).
- Figures are saved at ≥150 dpi.
- `report.pdf` is generated independently of the figures; re-run the three scripts before
  rebuilding the report if the model or the plotting code changes.
