"""Confound-controlled analysis of the instrument output (no re-run needed).

Addresses the worry that "decision difficulty" ||dQ/da|| is largely a proxy for the Q value
(goal proximity) in sparse-reward antmaze. Two checks:

1. **Control for Q.** Partial (rank) correlation of generative vs. decision difficulty with Q
   regressed out, plus a stratified analysis within Q-bands. If the wedge (off-diagonal mass)
   survives at fixed Q, it is not merely goal-proximity.

2. **De-saturated decision axis.** The action-Hessian spectral norm ||d^2Q/da^2|| measures the
   *sharpness of the local optimum*, which is less tied to the absolute Q magnitude than the
   gradient norm. We re-test the wedge against this axis.

Usage:
    cd ~/fql && python -m instrument.analyze --run_dir exp/fql/Debug/<run>/ [--epoch 1000000]
Reads ``<run_dir>/instrument/metrics.json`` and writes new figures alongside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _rank(x):
    """Rank-transform (average ranks not needed at this scale) -> standardized ranks."""
    r = np.argsort(np.argsort(x)).astype(float)
    return (r - r.mean()) / (r.std() + 1e-12)


def spearman(a, b):
    return float((_rank(a) * _rank(b)).mean())


def partial_spearman(a, b, control):
    """Spearman(a, b | control): correlation of rank-residuals after removing `control`."""
    ra, rb, rc = _rank(a), _rank(b), _rank(control)
    # Residualize ra and rb on rc (linear, since they are standardized ranks).
    ra_res = ra - (ra @ rc) / (rc @ rc) * rc
    rb_res = rb - (rb @ rc) / (rc @ rc) * rc
    return float((ra_res * rb_res).mean() / (ra_res.std() * rb_res.std() + 1e-12))


def offdiag_fraction(S, g):
    """Fraction of states in the two off-diagonal quadrants (median thresholds)."""
    sm, gm = np.median(S), np.median(g)
    waste = ((S >= sm) & (g < gm)).mean()      # curved + flat
    critical = ((S < sm) & (g >= gm)).mean()   # straight + sharp
    return float(waste), float(critical)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--metrics", default=None, help="override path to metrics.json")
    args = ap.parse_args()

    inst = Path(args.run_dir) / "instrument"
    mpath = Path(args.metrics) if args.metrics else inst / "metrics.json"
    d = json.load(open(mpath))
    ps = d["per_state"]
    S = np.array(ps["S_vel"])
    g = np.array(ps["value_sens"])
    q = np.array(ps["q"])
    H = np.array(ps.get("hess_specnorm", np.full_like(S, np.nan)))
    env = d.get("env_name", "")

    print(f"== confound analysis: {env}  (n={len(S)}) ==\n")

    # ---- 1. control for Q ------------------------------------------------------------- #
    print("1) Is the decision axis ||dQ/da|| just a proxy for Q (goal proximity)?")
    print(f"   spearman(val_sens, Q)             = {spearman(g, q):+.3f}  (high => confounded)")
    print(f"   spearman(S_vel,    Q)             = {spearman(S, q):+.3f}  (curvature vs value)")
    print(f"   raw      spearman(S_vel, val_sens)= {spearman(S, g):+.3f}")
    print(f"   PARTIAL  spearman(S_vel, val_sens | Q) = {partial_spearman(S, g, q):+.3f}")
    print()
    print("   Stratified within Q-quintiles (off-diagonal mass should persist if real):")
    qbins = np.quantile(q, np.linspace(0, 1, 6))
    for i in range(5):
        lo, hi = qbins[i], qbins[i + 1]
        mask = (q >= lo) & (q <= hi if i == 4 else q < hi)
        if mask.sum() < 30:
            continue
        rho = spearman(S[mask], g[mask])
        w, c = offdiag_fraction(S[mask], g[mask])
        print(f"     Q∈[{lo:7.1f},{hi:7.1f}]  n={mask.sum():4d}  "
              f"ρ(S,g)={rho:+.3f}  off-diag={100*(w+c):4.1f}%")
    print()

    # ---- 2. de-saturated decision axis: action-Hessian sharpness ---------------------- #
    print("2) De-saturated decision axis: action-Hessian spectral norm ||d^2Q/da^2||")
    print(f"   spearman(hess_specnorm, Q)        = {spearman(H, q):+.3f}  (vs {spearman(g,q):+.3f} for the gradient)")
    print(f"   spearman(S_vel, hess_specnorm)    = {spearman(S, H):+.3f}")
    print(f"   PARTIAL spearman(S_vel, hess | Q) = {partial_spearman(S, H, q):+.3f}")
    w, c = offdiag_fraction(S, H)
    print(f"   off-diagonal (S vs hess) = {100*(w+c):.1f}%  (waste {100*w:.1f}%, critical {100*c:.1f}%)")
    print()

    # ---- figures ---------------------------------------------------------------------- #
    # (a) wedge restricted to the informative-Q band (top quartile: near goal, critic not saturated)
    thr = np.quantile(q, 0.75)
    band = q >= thr
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(S[band], g[band], c=q[band], s=10, cmap="viridis")
    fig.colorbar(sc, ax=ax).set_label("Q")
    ax.set_xlabel("generative difficulty S(s)")
    ax.set_ylabel("decision difficulty ||dQ/da||")
    ax.set_title(f"wedge within informative-Q band (top 25% Q)\nρ={spearman(S[band], g[band]):+.3f}, n={band.sum()}")
    ax.grid(True, alpha=0.3)
    fig.savefig(inst / "wedge_qcontrolled.png", dpi=130, bbox_inches="tight")
    fig.savefig(inst / "wedge_qcontrolled.pdf", bbox_inches="tight")
    plt.close(fig)

    # (b) the Hessian-based wedge
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(S, H, c=q, s=8, alpha=0.6, cmap="viridis")
    fig.colorbar(sc, ax=ax).set_label("Q")
    ax.set_xlabel("generative difficulty S(s)")
    ax.set_ylabel("decision difficulty ||d^2Q/da^2|| (Hessian spec-norm)")
    ax.set_title(f"wedge with de-saturated axis\nρ(S,H)={spearman(S, H):+.3f}, partial|Q={partial_spearman(S, H, q):+.3f}")
    ax.grid(True, alpha=0.3)
    fig.savefig(inst / "wedge_hessian.png", dpi=130, bbox_inches="tight")
    fig.savefig(inst / "wedge_hessian.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"wrote wedge_qcontrolled.{{png,pdf}} and wedge_hessian.{{png,pdf}} -> {inst}")


if __name__ == "__main__":
    main()
