"""Pluggable ``state -> 2D coordinate`` projections for the per-state heatmaps.

The instrument produces a scalar per state (flow curvature ``S(s)`` or value sensitivity
``g(s)``). To *map* those over the state space we need a 2D coordinate per state. Which
coordinate is meaningful is task-specific, so it is pluggable:

- ``maze_xy``         : the agent's global ``(x, y)`` = ``obs[:2]`` for locomotion mazes
                        (antmaze / humanoidmaze / pointmaze). Gives the literal maze heatmap.
- ``pca2d``           : generic 2D PCA of the observations — a fallback for tasks with no
                        natural spatial axis (e.g. manipulation).
- ``puzzle_progress`` : a 1D "distance to goal" proxy lifted to 2D, for puzzle tasks (needs
                        the button-state layout; see the docstring).

Each projection maps observations ``(N, obs_dim) -> (N, 2)``.
"""

from __future__ import annotations

import numpy as np


def maze_xy(observations: np.ndarray, **_) -> np.ndarray:
    """Global ``(x, y)`` position of a locomotion-maze agent: ``obs[:, :2]``.

    Valid for ant/humanoid/point mazes, whose observation is ``[qpos, qvel]`` with
    ``qpos[:2]`` the torso/body xy (verified in ``ogbench/locomaze/ant.py:get_ob``).
    """
    obs = np.asarray(observations)
    return obs[:, :2].copy()


def pca2d(observations: np.ndarray, **_) -> np.ndarray:
    """Generic 2D projection via PCA (top-2 principal components).

    A task-agnostic fallback when there is no natural spatial axis. Standardises columns,
    then projects onto the two leading eigenvectors of the covariance. Useful for getting a
    first look at how curvature/value vary across a manipulation state space.
    """
    obs = np.asarray(observations, dtype=np.float64)
    x = obs - obs.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    x = x / std
    # SVD-based PCA: columns of Vt[:2] are the top components.
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def puzzle_progress(observations: np.ndarray, goal_button_states: np.ndarray | None = None,
                    button_slice: slice = slice(None), **_) -> np.ndarray:
    """1D puzzle "distance to goal" (Hamming) lifted to 2D for plotting.

    For OGBench puzzle tasks the observation contains the binary button states. Progress is
    the Hamming distance between the current and goal button configuration. We return
    ``(progress, 0)`` so it can flow through the same 2D heatmap/scatter code; in practice you
    would plot ``S`` vs ``progress`` as a 1D curve/violin.

    Parameters
    ----------
    button_slice
        Slice selecting the button-state columns within the observation.
    goal_button_states
        The target configuration (length = #buttons). If ``None``, returns the raw button
        sum as a coarse progress proxy.
    """
    obs = np.asarray(observations)
    buttons = obs[:, button_slice]
    if goal_button_states is None:
        prog = buttons.sum(axis=1)
    else:
        prog = np.abs(buttons - np.asarray(goal_button_states)[None]).sum(axis=1)
    return np.stack([prog, np.zeros_like(prog)], axis=1)


# Registry so ``run.py`` can pick a projection by name from the CLI / env.
PROJECTIONS = {
    "maze_xy": maze_xy,
    "pca2d": pca2d,
    "puzzle_progress": puzzle_progress,
}


def get_projection(name: str):
    if name not in PROJECTIONS:
        raise KeyError(f"Unknown projection '{name}'. Available: {sorted(PROJECTIONS)}")
    return PROJECTIONS[name]


def projection_for_env(env_name: str) -> str:
    """Heuristic default projection given an OGBench env name."""
    if "maze" in env_name:        # antmaze / humanoidmaze / pointmaze
        return "maze_xy"
    if "puzzle" in env_name:
        return "puzzle_progress"
    return "pca2d"
