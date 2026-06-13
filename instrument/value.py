"""Per-state action-value sensitivity instrument for an FQL critic (JAX).

This is the L4 instrument: the **value axis** of the motivating figure. Where ``flow.py``
measures *generative difficulty* (how curved the policy flow is), this measures *decision
difficulty* (how much the value depends on which action you pick).

For each state ``s`` we evaluate, at the policy's chosen action ``a* = pi(s)``:

- **value sensitivity** ``g(s) = || dQ/da |_{a=a*} ||_2`` — one backward pass. Large ``g``
  means the Q-landscape is steep in action space: small action changes swing the value a lot,
  so getting the action right *matters*. Small ``g`` means the value is flat in ``a``: many
  actions are roughly as good, so precise action generation is comparatively unimportant.

- **(optional) local value curvature** ``H(s) = d^2 Q / da^2 |_{a=a*}`` summarised by its
  spectral norm or trace — how sharply the value bends around the chosen action (a peaked vs.
  broad optimum). Cheap here because the action dim is small (8 for antmaze).

The eventual wedge (L4): plot ``g(s)`` (decision difficulty) against the flow curvature
``S(s)`` (generative difficulty) across states. Regions where they **diverge** —
flat-value-but-curved-flow, or sharp-value-but-straight-flow — are where decision-aware
straightening could spend or save capacity non-uniformly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _q_mean(agent, observations, actions):
    """Scalar-friendly critic value: mean over the Q-ensemble, shape ``(N,)``.

    FQL's critic returns ``(num_ensembles, N)``; we average the ensemble (matching how the
    actor loss consumes Q at ``agents/fql.py:71``). Using the mean keeps the gradient smooth;
    pass ``q_agg='min'`` semantics here if you prefer the conservative value.
    """
    qs = agent.network.select("critic")(observations, actions=actions)  # (E, N)
    return qs.mean(axis=0)                                               # (N,)


@jax.jit
def policy_action(agent, observations, seed):
    """The policy's chosen action ``a* = pi(s)`` (one-step actor), clipped to [-1, 1]."""
    return agent.sample_actions(observations, seed=seed)


@jax.jit
def value_sensitivity(agent, observations, actions):
    r"""Per-state value sensitivity ``g(s) = || dQ/da ||_2`` at the given actions.

    Computes the gradient of the (ensemble-mean) Q w.r.t. the action and returns its L2 norm,
    per state. This is the "decision difficulty" axis.

    Parameters
    ----------
    observations : (N, obs_dim).
    actions      : (N, action_dim) — typically the policy's chosen action ``a*`` (use
                   :func:`policy_action`), so we measure sensitivity at the operating point.

    Returns
    -------
    g : (N,) value-gradient norms.
    """
    # Sum-of-Q trick: d/da_i sum_j Q(s_j, a_j) = dQ(s_i, a_i)/da_i, so one grad call gives the
    # per-state action gradient without a Python loop.
    def q_sum(acts):
        return _q_mean(agent, observations, acts).sum()

    grads = jax.grad(q_sum)(actions)            # (N, action_dim)
    return jnp.linalg.norm(grads, axis=-1)      # (N,)


@jax.jit
def value_curvature(agent, observations, actions):
    r"""Per-state local value curvature at the given actions.

    Returns two summaries of the action-Hessian ``H = d^2 Q / da^2`` per state:

    - ``hess_trace`` : ``tr(H)`` — net convexity/concavity of the value around ``a*``.
    - ``hess_specnorm`` : ``||H||_2`` (largest singular value) — the sharpest local bend.

    The Hessian is ``(action_dim, action_dim)`` per state; for antmaze (8) / puzzle (5) this is
    tiny, so the full Hessian via ``jax.hessian`` vmapped over states is cheap.

    Returns
    -------
    (hess_trace, hess_specnorm) : each (N,).
    """
    def q_single(obs_row, act_row):
        # Q for one (s, a); shapes (obs_dim,), (action_dim,) -> scalar.
        return _q_mean(agent, obs_row[None], act_row[None])[0]

    # Hessian of a scalar Q w.r.t. the action, per state, via vmap.
    hess_fn = jax.vmap(jax.hessian(q_single, argnums=1), in_axes=(0, 0))
    H = hess_fn(observations, actions)               # (N, action_dim, action_dim)
    trace = jnp.trace(H, axis1=-2, axis2=-1)         # (N,)
    specnorm = jnp.linalg.norm(H, ord=2, axis=(-2, -1))  # (N,) largest singular value
    return trace, specnorm
