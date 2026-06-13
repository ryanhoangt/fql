"""Smoke + correctness tests for the FQL instrument (no checkpoint / env required).

Run:  cd ~/fql && python -m pytest instrument/test_instrument.py -q
   or: cd ~/fql && python instrument/test_instrument.py   (runs the same checks)

These build a *randomly-initialised* antmaze-shaped FQL agent so the whole pipeline can be
validated before a real checkpoint exists. Numerical correctness of the metric formulas is
checked against (a) FQL's own ``compute_flow_actions`` and (b) finite differences, mirroring
the analytic tests in the L1/L2 PyTorch repo.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from agents.fql import FQLAgent, get_config
from instrument.flow import (
    path_deviation_straightness,
    rollout_flow_trajectory,
    velocity_deviation_straightness,
)
from instrument.value import policy_action, value_curvature, value_sensitivity

OBS_DIM, ACT_DIM = 29, 8  # antmaze-large shapes


def _random_agent(seed=0):
    cfg = get_config()
    cfg["encoder"] = None
    return FQLAgent.create(seed, jnp.zeros((2, OBS_DIM)), jnp.zeros((2, ACT_DIM)), cfg)


def _states(n, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((n, OBS_DIM)), dtype=jnp.float32)


def test_rollout_matches_fql_reference():
    """Our trajectory rollout endpoint (clipped) must equal FQL's compute_flow_actions."""
    agent = _random_agent()
    obs = _states(6)
    noises = jnp.asarray(np.random.default_rng(1).standard_normal((6, ACT_DIM)), dtype=jnp.float32)
    K = int(agent.config["flow_steps"])
    traj = rollout_flow_trajectory(agent, obs, noises, n_steps=K)
    end = jnp.clip(traj[-1], -1, 1)
    ref = agent.compute_flow_actions(obs, noises=noises)
    assert traj.shape == (K + 1, 6, ACT_DIM)
    assert jnp.allclose(end, ref, atol=1e-5)


def test_path_deviation_straight_is_zero_curved_positive():
    """Path-deviation ~0 on a synthetic straight path; >0 on a curved one."""
    a0 = jnp.asarray(np.random.default_rng(2).standard_normal((10, ACT_DIM)), dtype=jnp.float32)
    a1 = jnp.asarray(np.random.default_rng(3).standard_normal((10, ACT_DIM)), dtype=jnp.float32)
    straight = jnp.stack([a0 + s * (a1 - a0) for s in jnp.linspace(0, 1, 11)], axis=0)
    assert float(path_deviation_straightness(straight).max()) < 1e-6

    # Curved: bow each path with a sinusoidal bump orthogonal to the chord (in dim 0).
    s = jnp.linspace(0, 1, 11)[:, None, None]
    bump = jnp.zeros_like(straight).at[:, :, 0].set((jnp.sin(jnp.pi * s) * 0.5)[..., 0])
    curved = straight + bump
    assert float(path_deviation_straightness(curved).mean()) > 1e-3


def test_path_deviation_matches_numpy_reference():
    """Cross-check the JAX path-deviation against an independent numpy reimplementation."""
    rng = np.random.default_rng(7)
    traj = rng.standard_normal((11, 8, ACT_DIM)).astype(np.float32)
    got = np.asarray(path_deviation_straightness(jnp.asarray(traj)))

    a, b = traj[0], traj[-1]
    seg = b - a
    seg_sq = (seg ** 2).sum(-1)
    ref = np.zeros(traj.shape[1])
    for i in range(traj.shape[1]):
        devs = []
        for k in range(traj.shape[0]):
            s = (traj[k, i] - a[i]) @ seg[i] / (seg_sq[i] + 1e-8)
            proj = a[i] + s * seg[i]
            devs.append(((traj[k, i] - proj) ** 2).sum())
        ref[i] = np.mean(devs) / (seg_sq[i] + 1e-8)
    assert np.allclose(got, ref, atol=1e-4)


def test_velocity_deviation_wiring_and_nonneg():
    """S_vel matches a hand recomputation at fixed t and is finite & non-negative."""
    agent = _random_agent()
    obs = _states(5)
    noises = jnp.asarray(np.random.default_rng(4).standard_normal((5, ACT_DIM)), dtype=jnp.float32)
    K = int(agent.config["flow_steps"])
    t = jnp.full((5, 1), 0.5)
    S = velocity_deviation_straightness(agent, obs, noises, n_steps=K, times=t)

    traj = rollout_flow_trajectory(agent, obs, noises, n_steps=K)
    a1 = traj[-1]
    a_t = 0.5 * noises + 0.5 * a1
    v = agent.network.select("actor_bc_flow")(obs, a_t, t, is_encoded=False)
    hand = jnp.sum(((a1 - noises) - v) ** 2, axis=-1)
    assert jnp.allclose(S, hand, atol=1e-5)
    assert bool(jnp.all(jnp.isfinite(S))) and bool(jnp.all(S >= 0))


def test_value_sensitivity_matches_finite_difference():
    """||dQ/da|| from autodiff agrees with central finite differences."""
    agent = _random_agent()
    obs = _states(4)
    a_star = policy_action(agent, obs, jax.random.PRNGKey(5))
    g = np.asarray(value_sensitivity(agent, obs, a_star))

    def qval(i, a):
        qs = agent.network.select("critic")(obs[i : i + 1], actions=jnp.asarray(a)[None])
        return float(qs.mean(axis=0)[0])

    eps = 1e-3
    a0 = np.asarray(a_star[0])
    fd = np.zeros(ACT_DIM)
    for j in range(ACT_DIM):
        ap, am = a0.copy(), a0.copy()
        ap[j] += eps
        am[j] -= eps
        fd[j] = (qval(0, ap) - qval(0, am)) / (2 * eps)
    assert abs(g[0] - np.linalg.norm(fd)) < 1e-2


def test_compute_instrument_end_to_end():
    """The full per-state pipeline runs and returns sane shapes on random weights."""
    from instrument.run import compute_instrument

    agent = _random_agent()
    obs = np.asarray(_states(50))
    m = compute_instrument(agent, obs, n_noise=3, n_steps=int(agent.config["flow_steps"]), seed=0)
    for k in ["S_vel", "S_path", "value_sens", "q", "hess_trace", "hess_specnorm", "chord_len"]:
        assert m[k].shape == (50,), k
        assert np.all(np.isfinite(m[k])), k
    assert np.all(m["S_vel"] >= 0) and np.all(m["value_sens"] >= 0)
    # value_curvature Hessian must be symmetric in expectation -> trace real, specnorm >= 0
    assert np.all(m["hess_specnorm"] >= 0)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} instrument tests passed.")
