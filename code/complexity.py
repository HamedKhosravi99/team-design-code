"""Fixed-confidence complexity of the two-margin decision under a shared read.

The deployment decision needs both margins positive,

    Delta_H = mu_T - mu_H > 0     and     Delta_A = mu_T - mu_A > 0,

where mu_A is known because the AI can be run on every case for free.  Two
purchasable observations carry the information: an assisted read (cost c_T,
variance s_T^2) which moves mu_T, and an unaided read (cost c_H, variance
s_H^2) which moves mu_H.  The assisted read therefore informs BOTH margins and
the unaided read informs only one.  That coupling is what the radiology data
forces on us, and it is what makes the problem depart from standard best-arm
identification, where each action informs its own parameter alone.

Writing Alt for the set of parameters failing the decision, the Chernoff
transportation argument bounds any delta-correct procedure by

    E[cost] >= Gamma*(Delta) log(1/delta) (1 + o(1)),
    Gamma*(Delta)^{-1} = sup_p inf_{theta in Alt} sum_a (p_a / c_a) KL_a(theta),

with p the fraction of budget spent on action a.  This module states the two
ingredients we prove, and checks both against brute force:

  IDENTITY   the TEAM-Design objective max(J_H, J_A) equals half the Chernoff
             characteristic time, so minimising it minimises Gamma*;
  CLOSED     Gamma* has a closed form with two regimes and a phase transition
             between them.

Run:  python design/complexity.py
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(20260829)


# ---------------------------------------------------------------------------
# The two boundary transports.  Alt is the union of two half-spaces.
# ---------------------------------------------------------------------------
def transport_A(nT, dA, sT2):
    """Boundary mu_T <= mu_A.  Only mu_T must move; mu_H is unconstrained."""
    return nT * dA ** 2 / (2 * sT2)


def transport_H(nT, nH, dH, sT2, sH2):
    """Boundary mu_T <= mu_H.  Both coordinates move, so the transport is a
    weighted projection and the two actions pool their information."""
    return dH ** 2 / (2 * (sT2 / nT + sH2 / nH))


def objective(nT, nH, dH, dA, sT2, sH2):
    """TEAM-Design objective: J_A uses assisted reads only, J_H pools both."""
    J_H = (sT2 / nT + sH2 / nH) / dH ** 2
    J_A = (sT2 / nT) / dA ** 2
    return max(J_H, J_A)


def check_identity(trials=200_000):
    """max(J_H, J_A) == 1 / (2 * inf_{theta in Alt} sum_a n_a KL_a)."""
    worst = 0.0
    for _ in range(trials):
        dH, dA = RNG.uniform(0.005, 0.3, 2)
        sT2, sH2 = RNG.uniform(0.2, 3.0, 2)
        nT, nH = RNG.uniform(1.0, 500.0, 2)
        inf_alt = min(transport_A(nT, dA, sT2), transport_H(nT, nH, dH, sT2, sH2))
        lhs = 1.0 / (2.0 * inf_alt)
        rhs = objective(nT, nH, dH, dA, sT2, sH2)
        worst = max(worst, abs(lhs - rhs) / rhs)
    return worst


# ---------------------------------------------------------------------------
def gamma_star(dH, dA, sT2, sH2, cT, cH):
    """Closed-form cost-constrained characteristic time, and the active regime.

    Regime 1 (the human comparison binds): the assisted-read count implied by
    the pooled boundary already satisfies the AI boundary, so the design is a
    cost-weighted Neyman split and the AI comparison rides free on reads bought
    for the human comparison.

    Regime 2 (the AI comparison binds): the assisted-read count is pinned by
    Delta_A alone, and unaided reads only need to close the residual
    Delta_H^2 - Delta_A^2.
    """
    sT, sH = np.sqrt(sT2), np.sqrt(sH2)
    k = np.sqrt(cH / cT)
    if dA ** 2 * (sT + sH * k) >= sT * dH ** 2:                       # regime 1
        return (2.0 / dH ** 2) * (sT * np.sqrt(cT) + sH * np.sqrt(cH)) ** 2, 1
    # regime 2 implies dH^2 > dA^2, so the residual below is strictly positive
    return 2.0 * (cT * sT2 / dA ** 2 + cH * sH2 / (dH ** 2 - dA ** 2)), 2


def gamma_brute(dH, dA, sT2, sH2, cT, cH, grid=400_000):
    """Minimise cost directly: fix n_T, then the pooled boundary fixes n_H."""
    L = 1.0
    B = dH ** 2 / (2 * L)
    lo = max(2 * L * sT2 / dA ** 2, sT2 / B)
    nT = np.exp(np.linspace(np.log(lo * (1 + 1e-12)), np.log(lo * 1e6), grid))
    nH = sH2 / (B - sT2 / nT)
    ok = nH > 0
    return float(np.min((cT * nT + cH * nH)[ok]))


def check_closed_form(trials=400):
    worst, regimes = 0.0, {1: 0, 2: 0}
    for _ in range(trials):
        dH, dA = RNG.uniform(0.02, 0.30, 2)
        sT2, sH2 = RNG.uniform(0.3, 2.5, 2)
        cT, cH = RNG.uniform(0.5, 5.0, 2)
        g, reg = gamma_star(dH, dA, sT2, sH2, cT, cH)
        regimes[reg] += 1
        worst = max(worst, abs(gamma_brute(dH, dA, sT2, sH2, cT, cH) - g) / g)
        if reg == 2:
            assert dH ** 2 > dA ** 2, "regime 2 must imply a positive residual"
    return worst, regimes


if __name__ == "__main__":
    print("=" * 74)
    print("IDENTITY: TEAM-Design objective == half the Chernoff characteristic time")
    print("=" * 74)
    w = check_identity()
    print(f"  worst relative discrepancy over 200,000 draws: {w:.3e}")

    print("\n" + "=" * 74)
    print("CLOSED FORM for the cost-constrained characteristic time Gamma*")
    print("=" * 74)
    w2, regs = check_closed_form()
    print(f"  worst relative error vs brute force: {w2:.3e}")
    print(f"  regime 1 (human comparison binds): {regs[1]} draws")
    print(f"  regime 2 (AI comparison binds):    {regs[2]} draws")

    print("\n" + "=" * 74)
    print("PHASE TRANSITION  Delta_A^2 (s_T + s_H sqrt(c_H/c_T)) = s_T Delta_H^2")
    print("=" * 74)
    # radiology-calibrated: assisted reads are cheaper than unaided ones
    sT2 = sH2 = 0.03
    cT, cH = 117.0, 176.0
    sT, sH = np.sqrt(sT2), np.sqrt(sH2)
    print(f"  chest X-ray costs c_T={cT:.0f}s, c_H={cH:.0f}s, residual variance {sT2}")
    for dH in (0.01, 0.02, 0.04, 0.08):
        crit = np.sqrt(sT * dH ** 2 / (sT + sH * np.sqrt(cH / cT)))
        print(f"    Delta_H={dH:.2f}:  AI comparison binds once |Delta_A| < {crit:.4f}")
    print("\n  Below that threshold the assisted-read count is set by the AI")
    print("  comparison alone and buying unaided reads cannot help it.")
