"""CLI: instrument a trained FQL policy — per-state flow curvature + value sensitivity.

Usage
-----
    python -m instrument.run --run_dir exp/fql/Debug/sd000_.../ --epoch 1000000 \
        --n_states 4000 --n_noise 8

Outputs (under ``--out`` or ``<run_dir>/instrument/``):
  - ``metrics.json``                : summary stats + the per-state arrays.
  - ``heatmap_curvature.png/.pdf``  : flow curvature S(s) over the projection (e.g. maze xy).
  - ``heatmap_value_sens.png/.pdf`` : value sensitivity ||dQ/da|| over the projection.
  - ``difficulty_scatter.png/.pdf`` : the L4 wedge — generative vs. decision difficulty.

The heavy lifting is split into a pure ``compute_instrument(agent, observations, ...)`` core
(no I/O, no env) so it can be unit-tested on randomly-initialised weights, and a thin CLI that
adds loading + figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from instrument import viz
from instrument.flow import (
    path_deviation_straightness,
    rollout_flow_trajectory,
    velocity_deviation_straightness,
)
from instrument.projections import get_projection, projection_for_env
from instrument.value import policy_action, value_curvature, value_sensitivity


# --------------------------------------------------------------------------- #
# Pure core: agent + states -> per-state metric arrays (no I/O)
# --------------------------------------------------------------------------- #


def compute_instrument(
    agent,
    observations: np.ndarray,
    *,
    n_noise: int = 8,
    time_grid=(0.1, 0.3, 0.5, 0.7, 0.9),
    n_steps: int = 10,
    with_hessian: bool = True,
    seed: int = 0,
) -> dict:
    """Compute per-state flow curvature and value sensitivity for a batch of states.

    For each state we average over ``n_noise`` prior draws ``a0 ~ N(0, I)`` and, for the
    velocity-deviation straightness, over the ``time_grid`` (Monte-Carlo over ``t``). Returns
    numpy arrays of shape ``(N,)`` (one value per state).

    Returned keys: ``S_vel``, ``S_path``, ``S_path_median``, ``value_sens``, ``q``,
    (``hess_trace``, ``hess_specnorm`` if ``with_hessian``), plus ``chord_len`` (for the
    near-degenerate-path diagnostic discussed in ``flow.py``).
    """
    obs = jnp.asarray(np.asarray(observations, dtype=np.float32))
    N = obs.shape[0]
    action_dim = int(agent.config["action_dim"])
    key = jax.random.PRNGKey(seed)

    # --- flow curvature: average over noise draws and the time grid ----------------- #
    svel_acc = jnp.zeros(N)
    spath_runs = []           # collect per-noise S_path to take a robust reduction
    chord_acc = jnp.zeros(N)
    for m in range(n_noise):
        key, nk = jax.random.split(key)
        noises = jax.random.normal(nk, (N, action_dim))

        traj = rollout_flow_trajectory(agent, obs, noises, n_steps=n_steps)
        spath_runs.append(np.asarray(path_deviation_straightness(traj)))
        chord_acc = chord_acc + jnp.linalg.norm(traj[-1] - noises, axis=-1)

        # velocity-deviation averaged over the time grid (MC over t).
        for t_val in time_grid:
            times = jnp.full((N, 1), float(t_val))
            svel_acc = svel_acc + velocity_deviation_straightness(
                agent, obs, noises, n_steps=n_steps, times=times
            )

    S_vel = np.asarray(svel_acc) / (n_noise * len(time_grid))
    spath_stack = np.stack(spath_runs, axis=0)               # (n_noise, N)
    S_path = spath_stack.mean(axis=0)
    S_path_median = np.median(spath_stack, axis=0)           # robust to tiny-chord blowups
    chord_len = np.asarray(chord_acc) / n_noise

    # --- value sensitivity at the policy's chosen action ---------------------------- #
    key, ak = jax.random.split(key)
    a_star = policy_action(agent, obs, ak)
    g = np.asarray(value_sensitivity(agent, obs, a_star))
    qs = agent.network.select("critic")(obs, actions=a_star)
    q = np.asarray(qs.mean(axis=0))

    out = {
        "S_vel": S_vel,
        "S_path": S_path,
        "S_path_median": S_path_median,
        "chord_len": chord_len,
        "value_sens": g,
        "q": q,
    }
    if with_hessian:
        tr, sn = value_curvature(agent, obs, a_star)
        out["hess_trace"] = np.asarray(tr)
        out["hess_specnorm"] = np.asarray(sn)
    return out


# --------------------------------------------------------------------------- #
# Summary + figures
# --------------------------------------------------------------------------- #


def _summary(metrics: dict) -> dict:
    """Scalar summary (mean/median/quantiles) of each per-state array, for the JSON header."""
    s = {}
    for k, v in metrics.items():
        v = np.asarray(v)
        s[k] = {
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "p10": float(np.quantile(v, 0.1)),
            "p90": float(np.quantile(v, 0.9)),
        }
    return s


def make_figures(metrics: dict, coords: np.ndarray, out: Path, env_name: str, projection: str):
    """Write the heatmaps + the L4 difficulty scatter."""
    spatial = projection == "maze_xy"
    # Curvature heatmap (log color — curvature spans orders of magnitude).
    fig = (viz.heatmap_2d if spatial else viz.scatter_spatial)(
        coords, metrics["S_vel"], title=f"flow curvature S_vel — {env_name}",
        clabel="S_vel", log_color=True,
    )
    viz.savefig(fig, out / "heatmap_curvature")

    # Value-sensitivity heatmap.
    fig = (viz.heatmap_2d if spatial else viz.scatter_spatial)(
        coords, metrics["value_sens"], title=f"value sensitivity ||dQ/da|| — {env_name}",
        clabel="||dQ/da||",
    )
    viz.savefig(fig, out / "heatmap_value_sens")

    # The L4 wedge: generative vs. decision difficulty, coloured by Q.
    fig, rho = viz.scatter_difficulty(
        metrics["S_vel"], metrics["value_sens"], color=metrics["q"], clabel="Q",
        title=f"generative vs. decision difficulty — {env_name}",
    )
    viz.savefig(fig, out / "difficulty_scatter")
    return rho


def main() -> None:
    parser = argparse.ArgumentParser(description="Instrument a trained FQL policy.")
    parser.add_argument("--run_dir", required=True, help="FQL run dir with params_*.pkl + flags.json")
    parser.add_argument("--epoch", required=True, type=int, help="Checkpoint epoch to restore.")
    parser.add_argument("--n_states", type=int, default=4000)
    parser.add_argument("--n_noise", type=int, default=8)
    parser.add_argument("--n_steps", type=int, default=None, help="Euler steps (default: agent flow_steps).")
    parser.add_argument("--projection", default=None, help="maze_xy | pca2d | puzzle_progress")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import json

    from instrument.loading import restore_fql_agent, sample_states

    agent, dataset, env_name = restore_fql_agent(args.run_dir, args.epoch, seed=args.seed)
    n_steps = args.n_steps or int(agent.config["flow_steps"])
    obs = sample_states(dataset, args.n_states, seed=args.seed)

    metrics = compute_instrument(agent, obs, n_noise=args.n_noise, n_steps=n_steps, seed=args.seed)

    proj_name = args.projection or projection_for_env(env_name)
    coords = get_projection(proj_name)(obs)

    out = Path(args.out) if args.out else Path(args.run_dir) / "instrument"
    out.mkdir(parents=True, exist_ok=True)
    rho = make_figures(metrics, coords, out, env_name, proj_name)

    payload = {
        "env_name": env_name,
        "projection": proj_name,
        "n_states": int(obs.shape[0]),
        "n_noise": args.n_noise,
        "n_steps": n_steps,
        "spearman_curvature_vs_value": rho,
        "summary": _summary(metrics),
        "per_state": {k: np.asarray(v).tolist() for k, v in metrics.items()},
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[instrument] {env_name}: S_vel mean={metrics['S_vel'].mean():.4f} "
          f"value_sens mean={metrics['value_sens'].mean():.4f} "
          f"spearman(S,g)={rho:.3f}  -> {out}")


if __name__ == "__main__":
    main()
