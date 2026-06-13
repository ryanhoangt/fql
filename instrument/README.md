# FQL policy instrument (L3 / L4)

Per-state **flow curvature** (generative difficulty) and **action-value sensitivity**
(decision difficulty) for a trained Flow Q-Learning policy. This is the research instrument
for *decision-aware flow straightening* — it reuses, in the FQL setting, the straightness
metric built on 2D toys in `decision-aware-straightening/`.

Runs in the **global conda env** (jax + ogbench + this fql repo), not the PyTorch uv env.

## What it computes (per state `s`)

- **`S_vel(s)`** — velocity-deviation straightness of the BC flow policy, self-coupling:
  `E_{a0,t} ||(â1 − a0) − v(s, a_t, t)||²`. 0 ⇒ the per-state action flow is straight (1-step
  samplable); large ⇒ curved (needs many flow steps). → `flow.py`
- **`S_path(s)`** — path-deviation: how far the integrated action trajectory bows off its
  chord. Coupling-free curvature proxy. → `flow.py`
- **`value_sens(s) = ||∂Q/∂a||`** — at the policy's action `a*=π(s)`. How much value depends
  on the action. → `value.py`
- **`hess_trace / hess_specnorm`** — local action-value curvature (optional). → `value.py`

## Run

```bash
cd ~/fql
python -m instrument.run --run_dir exp/fql/<group>/<exp>/ --epoch 1000000 \
    --n_states 4000 --n_noise 8
```

Outputs to `<run_dir>/instrument/`:
- `heatmap_curvature.{png,pdf}` — `S_vel` over the projection (maze xy for `*maze*`).
- `heatmap_value_sens.{png,pdf}` — `||∂Q/∂a||` over the projection.
- `difficulty_scatter.{png,pdf}` — **the L4 wedge**: generative vs. decision difficulty,
  Spearman ρ annotated. Off-diagonal structure (curved-but-flat-value, straight-but-sharp)
  is the motivating signal.
- `metrics.json` — summary stats + per-state arrays.

Projection is auto-selected by env (`maze_xy` for mazes, `puzzle_progress` for puzzle,
`pca2d` otherwise); override with `--projection`.

## Validate without a checkpoint

```bash
cd ~/fql && python -m instrument.test_instrument     # or: python -m pytest instrument/ -q
```
Builds a random antmaze-shaped FQL agent and checks the rollout against FQL's own
`compute_flow_actions`, path/velocity-deviation against analytic + numpy references, and
`||∂Q/∂a||` against finite differences.

## Files

| file | role |
|---|---|
| `flow.py` | trajectory rollout + both straightness metrics (JAX) |
| `value.py` | `||∂Q/∂a||` and action-Hessian summaries |
| `projections.py` | pluggable `state → 2D` (maze xy / PCA / puzzle progress) |
| `viz.py` | spatial heatmap + L4 difficulty scatter |
| `loading.py` | restore agent + dataset from a run dir |
| `run.py` | CLI: load → compute → figures + json (pure `compute_instrument` core) |
| `test_instrument.py` | smoke + correctness tests on random weights |
