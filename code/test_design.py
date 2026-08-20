"""Pre-run checks required by Appendix B.8 before the final simulation.

  1. every method satisfies the same expected budget;
  2. on fully observed data the estimator targets the known simulated margins;
  3. setting all q_j = 1 reproduces the complete-data estimator;
  4. the allocation solver returns a feasible, in-range design;
  5. the copula generator reproduces the specified Bernoulli marginals.

Run:  python design/test_design.py
"""

from __future__ import annotations

import numpy as np

from team_design import (
    SCENARIOS, draw, equal_cost_split_alloc, fit_pilot, neyman_alloc,
    oracle_objective, replay_and_estimate, team_design_alloc, true_margins,
    uniform_alloc,
)

TAU, Q_MIN, BUDGET = 0.03, 0.02, 0.4
FAIL = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def _designs(scenario, rng, c=None, budget=BUDGET):
    c = c or {"H": np.ones(2), "A": np.ones(2)}
    W, T, H, A = draw(scenario, 4000, rng)
    p = fit_pilot(W, T, H, A)
    u = {j: p.s[j] / p.d2(j, TAU) for j in ("H", "A")}
    k = {j: p.kappa[j] / p.d2(j, TAU) for j in ("H", "A")}
    q_team, lam, obj, _ = team_design_alloc(u, k, c, budget, Q_MIN)
    u_or, k_or = oracle_objective(scenario, TAU)
    q_or, *_ = team_design_alloc(u_or, k_or, c, budget, Q_MIN)
    return {
        "TEAM-Design": q_team,
        "Neyman": neyman_alloc(p.s, c, budget, Q_MIN),
        "Uniform": uniform_alloc(c, budget, Q_MIN),
        "EqualCost": equal_cost_split_alloc(c, budget, Q_MIN),
        "Oracle": q_or,
    }, p, c


print("1. Every method meets the same expected budget")
rng = np.random.default_rng(1)
for scen in SCENARIOS:
    designs, _, c = _designs(scen, rng)
    for name, q in designs.items():
        cost = float(np.mean(c["H"] * q["H"] + c["A"] * q["A"]))
        check(f"{scen:11s} {name:12s} expected cost = budget",
              abs(cost - BUDGET) < 1e-6, f"cost={cost:.6f}")

print("\n1b. Same expected budget under the unequal-cost setting (c_H/c_A = 5)")
c5 = {"H": np.full(2, 5.0), "A": np.ones(2)}
for scen in ["bottleneck"]:
    designs, _, _ = _designs(scen, rng, c=c5, budget=1.0)
    for name, q in designs.items():
        cost = float(np.mean(c5["H"] * q["H"] + c5["A"] * q["A"]))
        check(f"{scen:11s} {name:12s} expected cost = 1.0",
              abs(cost - 1.0) < 1e-6, f"cost={cost:.6f}")

print("\n2. On fully observed data the estimator targets the known margins")
rng = np.random.default_rng(2)
for scen in SCENARIOS:
    dH, dA = true_margins(scen)
    est = {"H": [], "A": []}
    for _ in range(400):
        W, T, H, A = draw(scen, 4000, rng)
        est["H"].append(T.mean() - H.mean())
        est["A"].append(T.mean() - A.mean())
    for j, truth in (("H", dH), ("A", dA)):
        mean = float(np.mean(est[j]))
        mcse = float(np.std(est[j], ddof=1) / np.sqrt(len(est[j])))
        check(f"{scen:11s} complete-data Delta_{j} unbiased",
              abs(mean - truth) < 3 * mcse, f"{mean:+.4f} vs {truth:+.4f}")

print("\n3. Setting every q_j = 1 reproduces the complete-data estimator")
rng = np.random.default_rng(3)
W, T, H, A = draw("bottleneck", 3000, rng)
p = fit_pilot(W, T, H, A)
q1 = {"H": np.ones(2), "A": np.ones(2)}
c = {"H": np.ones(2), "A": np.ones(2)}
r = replay_and_estimate(W, T, H, A, q1, p.m, c, np.random.default_rng(4))
check("q=1 reproduces T.mean()-H.mean()", abs(r["delta_H"] - (T.mean() - H.mean())) < 1e-12,
      f"{r['delta_H']:+.10f}")
check("q=1 reproduces T.mean()-A.mean()", abs(r["delta_A"] - (T.mean() - A.mean())) < 1e-12,
      f"{r['delta_A']:+.10f}")
check("q=1 replays every unit", r["nreplay_H"] == len(W) and r["nreplay_A"] == len(W))

print("\n4. The selective-replay estimator is unbiased for the population margins")
rng = np.random.default_rng(5)
for scen in ["bottleneck", "null"]:
    dH, dA = true_margins(scen)
    Wp, Tp, Hp, Ap = draw(scen, 500, rng)
    pil = fit_pilot(Wp, Tp, Hp, Ap)
    u = {j: pil.s[j] / pil.d2(j, TAU) for j in ("H", "A")}
    k = {j: pil.kappa[j] / pil.d2(j, TAU) for j in ("H", "A")}
    q, *_ = team_design_alloc(u, k, c, BUDGET, Q_MIN)
    got = {"H": [], "A": []}
    for _ in range(1500):
        W, T, H, A = draw(scen, 3000, rng)
        r = replay_and_estimate(W, T, H, A, q, pil.m, c, rng)
        got["H"].append(r["delta_H"])
        got["A"].append(r["delta_A"])
    for j, truth in (("H", dH), ("A", dA)):
        mean = float(np.mean(got[j]))
        mcse = float(np.std(got[j], ddof=1) / np.sqrt(len(got[j])))
        check(f"{scen:11s} selective-replay Delta_{j} unbiased",
              abs(mean - truth) < 3.5 * mcse,
              f"{mean:+.4f} vs {truth:+.4f} (mcse {mcse:.4f})")

print("\n5. Allocation designs are feasible and in range")
rng = np.random.default_rng(6)
designs, _, _ = _designs("bottleneck", rng)
for name, q in designs.items():
    ok = all((q[j] >= Q_MIN - 1e-12).all() and (q[j] <= 1 + 1e-12).all() for j in ("H", "A"))
    check(f"{name:12s} q within [q_min, 1]", ok)

print("\n6. The copula generator reproduces the specified Bernoulli marginals")
rng = np.random.default_rng(7)
for rho in (0.25, 0.50, 0.75):
    W, T, H, A = draw("bottleneck", 400_000, rng, rho=rho)
    ok = True
    for key, Y in (("pT", T), ("pH", H), ("pA", A)):
        for w in (0, 1):
            got = Y[W == w].mean()
            want = SCENARIOS["bottleneck"][key][w]
            ok &= abs(got - want) < 0.01
    check(f"rho={rho:.2f} marginals preserved", ok)

print("\n" + ("ALL PRE-RUN CHECKS PASSED" if not FAIL else f"{len(FAIL)} CHECK(S) FAILED: {FAIL}"))
raise SystemExit(1 if FAIL else 0)
