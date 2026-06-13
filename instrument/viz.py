"""Plotting for the instrument: per-state heatmaps and the L4 motivating scatter.

Two figure types:

- :func:`heatmap_2d` — bin a per-state scalar (flow curvature ``S(s)`` or value sensitivity
  ``g(s)``) over a 2D coordinate (e.g. maze xy) and show the mean per cell. This is the L3
  deliverable: "where in the state space is the policy flow curved / the value sensitive?"

- :func:`scatter_difficulty` — the L4 wedge figure: generative difficulty ``S(s)`` (x) vs.
  decision difficulty ``g(s)`` (y), one point per state. Tight correlation ⇒ the thesis is
  weak; visible divergence (flat-value-but-curved, sharp-value-but-straight) ⇒ the wedge.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def savefig(fig, path, also_pdf: bool = True):
    """Save a figure as PNG (+ PDF), creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=130, bbox_inches="tight")
    if also_pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def heatmap_2d(coords, values, bins: int = 40, title: str = "", clabel: str = "",
               reduce: str = "mean", log_color: bool = False):
    """Bin a per-state scalar over 2D coordinates and plot the per-cell reduction.

    Parameters
    ----------
    coords : (N, 2) per-state coordinates (e.g. maze xy from a projection).
    values : (N,) per-state scalar (curvature or value sensitivity).
    bins   : grid resolution.
    reduce : "mean" or "median" within each cell.
    log_color : color on a log scale (useful when curvature spans orders of magnitude).

    Empty cells (no states) are left blank (NaN).
    """
    coords = np.asarray(coords)
    values = np.asarray(values)
    x, y = coords[:, 0], coords[:, 1]

    xedges = np.linspace(x.min(), x.max(), bins + 1)
    yedges = np.linspace(y.min(), y.max(), bins + 1)
    xi = np.clip(np.digitize(x, xedges) - 1, 0, bins - 1)
    yi = np.clip(np.digitize(y, yedges) - 1, 0, bins - 1)

    grid = np.full((bins, bins), np.nan)
    for cx in range(bins):
        for cy in range(bins):
            mask = (xi == cx) & (yi == cy)
            if mask.any():
                v = values[mask]
                grid[cy, cx] = np.median(v) if reduce == "median" else np.mean(v)

    plot_grid = np.log10(grid + 1e-12) if log_color else grid
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(plot_grid, origin="lower", aspect="auto",
                   extent=[x.min(), x.max(), y.min(), y.max()], cmap="viridis")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label((("log10 " if log_color else "") + clabel) or "value")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    return fig


def scatter_spatial(coords, values, title: str = "", clabel: str = "", log_color: bool = False):
    """Scatter states at their 2D coords, coloured by the per-state scalar.

    Better than a binned heatmap when state coverage is sparse/irregular (common in offline
    datasets): every state is shown, no empty-cell artefacts.
    """
    coords = np.asarray(coords)
    values = np.asarray(values)
    c = np.log10(values + 1e-12) if log_color else values
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=c, s=6, cmap="viridis")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label((("log10 " if log_color else "") + clabel) or "value")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_title(title)
    return fig


def scatter_difficulty(curvature, value_sens, title: str = "generative vs. decision difficulty",
                       color=None, clabel: str = ""):
    """The L4 wedge figure: flow curvature ``S(s)`` (x) vs. value sensitivity ``g(s)`` (y).

    Parameters
    ----------
    curvature  : (N,) generative difficulty (flow straightness ``S``).
    value_sens : (N,) decision difficulty (``||dQ/da||``).
    color      : optional (N,) third quantity to colour by (e.g. Q value, or maze region).

    Look for **off-diagonal** structure: states that are curved-but-flat-value or
    straight-but-sharp-value are the regions where decision-aware straightening could act
    non-uniformly. A Spearman correlation is annotated for reference.
    """
    curvature = np.asarray(curvature)
    value_sens = np.asarray(value_sens)

    # Spearman (rank) correlation — robust to the heavy tails of curvature.
    def _spearman(a, b):
        ra = np.argsort(np.argsort(a))
        rb = np.argsort(np.argsort(b))
        ra = (ra - ra.mean()) / (ra.std() + 1e-12)
        rb = (rb - rb.mean()) / (rb.std() + 1e-12)
        return float((ra * rb).mean())

    rho = _spearman(curvature, value_sens)

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(curvature, value_sens, c=color, s=8, alpha=0.6,
                    cmap="plasma" if color is not None else None)
    if color is not None:
        fig.colorbar(sc, ax=ax).set_label(clabel or "color")
    ax.set_xlabel("generative difficulty  S(s)  (flow curvature)")
    ax.set_ylabel("decision difficulty  ||dQ/da||")
    ax.set_title(f"{title}\nSpearman ρ = {rho:.3f}")
    ax.grid(True, alpha=0.3)
    return fig, rho
