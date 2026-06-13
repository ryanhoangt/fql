"""Per-state flow-curvature instrument for an FQL policy (JAX).

This is the L3 instrument: it measures, *for each state s*, how curved the FQL **BC flow
policy** is in action space. It is the direct JAX port of the PyTorch reference in
``decision-aware-straightening/src/fm2d/metrics.py`` — the math is identical; the only
differences are (a) the velocity field is conditioned on the observation ``s``, and (b) we
report a **per-state** scalar instead of a single global number, so we can map curvature
across the state space.

Background
----------
FQL trains a velocity field ``v_theta(s, a_t, t)`` with the OT-CFM loss in *action* space
(``agents/fql.py:actor_loss``): ``a_0 ~ N(0, I)``, ``a_1 = data action``,
``a_t = (1-t) a_0 + t a_1``, target ``a_1 - a_0``. For a *fixed* state ``s`` this is exactly
the 2D toy flow we studied, so the same straightness theory applies:

- A *straight* per-state flow (velocity constant along each trajectory) can be integrated in
  ONE step, so few-NFE / one-step action sampling is accurate there.
- A *curved* per-state flow needs many ODE steps. Curvature concentrates where the policy's
  action distribution ``p(a | s)`` is multimodal (e.g. a maze junction: go left OR right).

We implement the same two estimators as the toys:

- ``velocity_deviation_straightness``: ``S_vel(s) = E_{a0,t} ||(â1 - a0) - v(s, a_t, t)||^2``
  using each state's **own induced coupling** ``â1 = ODE(a0; v(s, ., .))`` (the principled
  "self-coupling" straightness — see the L1/L2 discussion).
- ``path_deviation_straightness``: mean squared deviation of the sampled action trajectory
  from its straight chord, aggregate-normalised by chord length (robust to tiny chords).

Both return arrays of shape ``(N,)`` — one curvature value per input state.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp


# --------------------------------------------------------------------------- #
# Calling the FQL BC-flow velocity field
# --------------------------------------------------------------------------- #


def _maybe_encode(agent, observations):
    """Encode pixel observations once if the agent uses a visual encoder, else passthrough.

    For state-based tasks (antmaze, puzzle) ``config['encoder']`` is ``None`` and this is a
    no-op. For visual tasks we encode with ``actor_bc_flow_encoder`` and downstream calls
    pass ``is_encoded=True`` so the CNN runs only once per state.
    """
    if agent.config["encoder"] is not None:
        return agent.network.select("actor_bc_flow_encoder")(observations), True
    return observations, False


def bc_flow_velocity(agent, observations, actions, times, is_encoded):
    """Evaluate ``v_theta(s, a_t, t)`` — FQL's BC-flow velocity field.

    Parameters
    ----------
    observations : (N, obs_dim) (or encoded features if ``is_encoded``).
    actions      : (N, action_dim) — the current point ``a_t`` on the path.
    times        : (N, 1) — the flow time ``t in [0, 1]``.
    is_encoded   : whether ``observations`` are already encoder features.

    Returns velocity of shape ``(N, action_dim)``.
    """
    return agent.network.select("actor_bc_flow")(observations, actions, times, is_encoded=is_encoded)


# --------------------------------------------------------------------------- #
# Trajectory-returning flow rollout (Euler) — the analog of integrate(..., return_trajectory)
# --------------------------------------------------------------------------- #


@functools.partial(jax.jit, static_argnames=("n_steps",))
def rollout_flow_trajectory(agent, observations, noises, n_steps: int = 10):
    """Integrate the per-state action ODE and return the FULL trajectory.

    Mirrors ``FQLAgent.compute_flow_actions`` (Euler, ``flow_steps``) but keeps every
    intermediate point so we can read curvature off the path. Integrates::

        a_{k+1} = a_k + (1/K) * v_theta(s, a_k, t_k),   t_k = k/K,   a_0 = noise.

    Parameters
    ----------
    observations : (N, obs_dim) raw observations.
    noises       : (N, action_dim) initial points ``a_0 ~ N(0, I)``.
    n_steps      : number of Euler steps ``K``.

    Returns
    -------
    traj : (K+1, N, action_dim) — the action-space path, including the initial noise and the
           final (unclipped) action. NOTE: we do NOT clip to [-1, 1] here, because clipping
           would distort the geometry we are trying to measure.
    """
    enc_obs, is_encoded = _maybe_encode(agent, observations)

    def step(a, k):
        t = jnp.full((*enc_obs.shape[:-1], 1), k / n_steps)
        v = bc_flow_velocity(agent, enc_obs, a, t, is_encoded)
        return a + v / n_steps, a  # carry next action; emit current action

    # scan over k = 0..K-1, collecting a_0..a_{K-1}, then append a_K.
    a_final, prefix = jax.lax.scan(step, noises, jnp.arange(n_steps))
    traj = jnp.concatenate([prefix, a_final[None]], axis=0)  # (K+1, N, action_dim)
    return traj


# --------------------------------------------------------------------------- #
# Straightness metric 1: velocity-deviation (self-coupling), per state
# --------------------------------------------------------------------------- #


@functools.partial(jax.jit, static_argnames=("n_steps",))
def velocity_deviation_straightness(agent, observations, noises, n_steps: int = 10, times=None):
    r"""Per-state velocity-deviation straightness ``S_vel(s)`` (self-coupling).

    For each state ``s`` and noise sample ``a_0``:
      1. roll out the flow to get the induced endpoint ``â1 = ODE(a0; v(s, ., .))``;
      2. form the STRAIGHT interpolant ``a_t = (1-t) a0 + t â1`` at a sampled ``t``;
      3. accumulate ``|| (â1 - a0) - v(s, a_t, t) ||^2``.

    ``S_vel(s) = 0`` iff the marginal velocity equals the secant ``â1 - a0`` everywhere along
    the path, i.e. the per-state flow is perfectly straight.

    Parameters
    ----------
    observations : (N, obs_dim).
    noises       : (N, action_dim) — one ``a_0`` per state (call repeatedly / batch states
                   with multiple noises for a smoother estimate; see ``run.py``).
    times        : optional (N, 1) times; if ``None``, caller should pass a fixed grid or
                   random draw. We accept it as an argument (not an internal RNG) so the
                   estimate is reproducible and jit-friendly.

    Returns
    -------
    S_vel : (N,) per-state straightness.
    """
    enc_obs, is_encoded = _maybe_encode(agent, observations)

    # 1. induced endpoint â1 via full rollout (re-encode avoided by passing raw obs once).
    traj = rollout_flow_trajectory(agent, observations, noises, n_steps=n_steps)
    a1_hat = traj[-1]                                  # (N, action_dim)
    secant = a1_hat - noises                           # (N, action_dim)

    # 2. straight interpolant at time t.
    if times is None:
        times = jnp.full((enc_obs.shape[0], 1), 0.5)   # default: midpoint probe
    a_t = (1.0 - times) * noises + times * a1_hat

    # 3. squared deviation of marginal velocity from the secant.
    v = bc_flow_velocity(agent, enc_obs, a_t, times, is_encoded)
    return jnp.sum((secant - v) ** 2, axis=-1)         # (N,)


# --------------------------------------------------------------------------- #
# Straightness metric 2: path-deviation, per state (no coupling needed)
# --------------------------------------------------------------------------- #


@jax.jit
def path_deviation_straightness(traj, eps: float = 1e-8):
    r"""Per-state path-deviation straightness from a sampled trajectory.

    Given ``traj`` of shape ``(K+1, N, d)`` with endpoints ``a = traj[0]``, ``b = traj[-1]``,
    measure how far each interior point strays from the chord ``a -> b``::

        dev_i = mean_k || a_k - proj_{[a_i, b_i]}(a_k) ||^2,
        S_path(i) = dev_i / (||b_i - a_i||^2 + eps).

    Unlike the global toy metric (which aggregates over a batch), here we return a value
    *per trajectory* so it maps to a per-state curvature. We keep the per-path normalisation
    but guard it with ``eps``; for the run-level summary, ``run.py`` reports a robust reduction
    and flags any near-zero-chord states. ``S_path = 0`` for a path lying on its chord.

    Returns
    -------
    S_path : (N,) per-state path curvature proxy.
    """
    a = traj[0]                                        # (N, d)
    b = traj[-1]                                       # (N, d)
    seg = b - a                                        # (N, d)
    seg_sq = jnp.sum(seg ** 2, axis=-1)                # (N,)

    rel = traj - a[None]                               # (K+1, N, d)
    dots = jnp.sum(rel * seg[None], axis=-1, keepdims=True)   # (K+1, N, 1)
    s = dots / (seg_sq[None, :, None] + eps)           # (K+1, N, 1)
    proj = a[None] + s * seg[None]                     # (K+1, N, d)
    dev = jnp.sum((traj - proj) ** 2, axis=-1)         # (K+1, N)

    dev_per_path = jnp.mean(dev, axis=0)               # (N,)
    return dev_per_path / (seg_sq + eps)               # (N,)
