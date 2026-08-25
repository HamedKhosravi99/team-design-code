"""Run every experiment specified in Appendix C and save one row per replication.

Primary runs
  bottleneck / balanced / null (+ reversed pilot)     2000 / 2000 / 5000 reps
  unequal cost, c_H/c_A = 5                           2000 reps
  Gaussian acquisition, 4 gap cells                   2000 reps
Sensitivity
  cost ratio 2, 10                                    2000 reps
  correlation rho in {0.25, 0.50, 0.75}, all scenarios
  n_pilot in {250, 500, 1000}, n_eval in {1000, 3000, 10000}
  Gaussian power targets 0.70 / 0.80

Output: results/rows_*.csv (one row per replication) — never edited by hand.
Run:  python code/run_experiments.py
"""

from __future__ import annotations

import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from team_design import (
    SCENARIOS, draw, equal_cost_split_alloc, fit_pilot, gaussian_pilot,
    gaussian_run, neyman_alloc, oracle_objective, replay_and_estimate,
    team_design_alloc, true_margins, uniform_alloc,
)

NO_DELTA = {"H": 0.0, "A": 0.0}

# --- frozen configuration (Appendix C.3, C.6, C.8) -------------------------
TAU = 0.03
Q_MIN = 0.02
BUDGET = 0.4                 # baseline measurements per evaluation task
N_PILOT = 500
N_EVAL = 3000
REPS_ALT = 2000              # sensitivity sweeps
REPS_NULL = 5000
REPS_PRIMARY = 20000         # headline scenarios reported in Tables 1-2
PRICE = 0.6                  # value of an engineer-hour in task-success units
DELTA_MIN = 0.02             # pre-specified minimum meaningful margin
SEED = 20260829

# Gaussian study (Appendix C.5).  The total budget is fixed and the pilot is
# charged to it, so every method spends exactly N_GAUSS measurements.
N_GAUSS = 20000
PILOT_FRAC = 0.10
GAUSS_METHODS = ("team", "eig", "decision-wellspec", "decision-diffuse",
                 "decision-misspec", "equal", "oracle")
GAUSS_GRID = [(0.02, 0.02), (0.02, 0.05), (0.02, 0.10), (0.05, 0.10)]
GAUSS_NULL = [(0.0, 0.0), (0.0, 0.10)]


def _gauss_prior(method, dH, dA):
    """Prior for each decision-targeted variant (Appendix C.5)."""
    if method == "decision-wellspec":
        return (dH, dA), 0.1
    if method == "decision-diffuse":
        return (0.0, 0.0), 10.0
    if method == "decision-misspec":
        # larger prior mean deliberately placed on the truly harder endpoint
        return ((max(dH, dA), min(dH, dA)) if dH <= dA else (min(dH, dA), max(dH, dA))), 0.1
    return None, 10.0

def _key(text: str) -> int:
    """Deterministic stream key: Python's hash() is randomised per process."""
    return int(zlib.crc32(text.encode()) & 0x7FFFFFFF)


OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
UNIT_COST = {"H": np.ones(2), "A": np.ones(2)}


def oracle_design(scenario, c, budget, price=0.0, delta_min=None):
    """The oracle uses only true quantities, so it is fixed within a run."""
    u_or, k_or = oracle_objective(scenario, TAU, price, delta_min)
    q_or, lam_or, _, _ = team_design_alloc(u_or, k_or, c, budget, Q_MIN)
    return q_or, lam_or


def designs_for(pilot, c, budget, oracle, delta_min=None):
    """Build every allocation from the same pilot, under the same budget."""
    u = {j: pilot.s[j] / pilot.d2(j, TAU, delta_min) for j in ("H", "A")}
    k = {j: pilot.kappa[j] / pilot.d2(j, TAU, delta_min) for j in ("H", "A")}
    q_team, lam_H, obj, per = team_design_alloc(u, k, c, budget, Q_MIN)
    return {
        "TEAM-Design": (q_team, lam_H),
        "Neyman": (neyman_alloc(pilot.s, c, budget, Q_MIN), np.nan),
        "Uniform": (uniform_alloc(c, budget, Q_MIN), np.nan),
        "EqualCost": (equal_cost_split_alloc(c, budget, Q_MIN), np.nan),
        "Oracle": oracle,
    }


def run_replay(tag, scenario, reps, *, c=UNIT_COST, budget=BUDGET, rho=0.0,
               reverse_pilot=False, n_pilot=N_PILOT, n_eval=N_EVAL,
               methods=("TEAM-Design", "Neyman", "Uniform", "Oracle"), seed=SEED,
               price=0.0, delta_min=None):
    """Paired design: same pilot and same evaluation potential outcomes for
    every method within a replication; only the replay indicators differ."""
    dm = delta_min or NO_DELTA
    dH, dA = true_margins(scenario, price)
    oracle = oracle_design(scenario, c, budget, price, delta_min)
    rows = []
    t0 = time.time()
    for r in range(reps):
        rng = np.random.default_rng([seed, _key(tag), r])
        Wp, Tp, Hp, Ap = draw(scenario, n_pilot, rng, rho=rho, price=price)
        pilot = fit_pilot(Wp, Tp, Hp, Ap, reverse=reverse_pilot)
        built = designs_for(pilot, c, budget, oracle, delta_min)
        W, T, H, A = draw(scenario, n_eval, rng, rho=rho, price=price)   # shared
        for name in methods:
            q, lam_H = built[name]
            rrng = np.random.default_rng([seed, _key(tag + name), r])
            res = replay_and_estimate(W, T, H, A, q, pilot.m, c, rrng, dm)
            res.update(tag=tag, scenario=scenario, method=name, rep=r,
                       true_dH=dH, true_dA=dA, lambda_H=lam_H, rho=rho,
                       reversed_pilot=int(reverse_pilot), budget=budget,
                       n_pilot=n_pilot, n_eval=n_eval, price=price,
                       delta_H=dm["H"], delta_A=dm["A"],
                       cost_ratio=float(np.mean(c["H"]) / np.mean(c["A"])))
            # share of realised cost spent on the harder (smaller-margin) endpoint
            hard = "H" if dH <= dA else "A"
            spend_hard = float(np.mean(c[hard]) * res[f"qbar_{hard}"])
            spend_all = sum(float(np.mean(c[j]) * res[f"qbar_{j}"]) for j in ("H", "A"))
            res["share_hard_endpoint"] = spend_hard / spend_all
            rows.append(res)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"rows_{tag}.csv", index=False)
    dec = df.groupby("method").decision.mean()
    print(f"  {tag:34s} {time.time()-t0:6.1f}s  " +
          "  ".join(f"{m}={dec[m]:.3f}" for m in methods))
    return df


def run_gaussian(reps=REPS_ALT, n_total=N_GAUSS, pilot_frac=PILOT_FRAC,
                 grid=None, tag="gaussian", seed=SEED):
    """Appendix C.5.  Paired design: within a replication every method sees the
    same pilot draw and the same total budget; only the split differs."""
    grid = grid or GAUSS_GRID
    n_pilot = max(2, int(round(pilot_frac * n_total)))
    n_eval = n_total - n_pilot
    rows, t0 = [], time.time()
    for (dH, dA) in grid:
        harder = "H" if dH <= dA else "A"
        for r in range(reps):
            prng = np.random.default_rng([seed, _key(f"gp{tag}{dH}{dA}"), r])
            pilot = gaussian_pilot(dH, dA, n_pilot, prng)     # shared draw
            for method in GAUSS_METHODS:
                rng = np.random.default_rng([seed, _key(f"g{tag}{method}{dH}{dA}"), r])
                pm, ps = _gauss_prior(method, dH, dA)
                res = gaussian_run(method, n_eval, pilot, dH, dA, rng,
                                   tau=TAU, prior_mean=pm, prior_sd=ps)
                res.update(tag=tag, method=method, rep=r, n_total=n_total,
                           n_pilot=n_pilot, n_eval=n_eval, true_dH=dH, true_dA=dA,
                           share_hard_endpoint=(res["nH"] if harder == "H"
                                                else res["nA"]) / n_eval)
                rows.append(res)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"rows_{tag}.csv", index=False)
    print(f"  {tag + ' (' + str(len(grid)) + ' cells x 7 methods)':34s} "
          f"{time.time()-t0:6.1f}s")
    return df


def run_gaussian_pilot_sweep(reps=1200, seed=SEED):
    """How much of the budget the pilot needs before the split is informative."""
    rows, t0 = [], time.time()
    for pf in (0.02, 0.05, 0.10, 0.20, 0.35):
        n_pilot = int(round(pf * N_GAUSS))
        n_eval = N_GAUSS - n_pilot
        for (dH, dA) in [(0.02, 0.10)]:
            for r in range(reps):
                prng = np.random.default_rng([seed, _key(f"pf{pf}{dH}{dA}"), r])
                pilot = gaussian_pilot(dH, dA, n_pilot, prng)
                for method in ("team", "eig", "decision-diffuse", "oracle"):
                    rng = np.random.default_rng([seed, _key(f"pfm{pf}{method}"), r])
                    pm, ps = _gauss_prior(method, dH, dA)
                    res = gaussian_run(method, n_eval, pilot, dH, dA, rng,
                                       tau=TAU, prior_mean=pm, prior_sd=ps)
                    rows.append(dict(pilot_frac=pf, method=method, rep=r,
                                     true_dH=dH, true_dA=dA,
                                     decision=res["decision"],
                                     share_hard_endpoint=res["nH"] / n_eval))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rows_gaussian_pilot.csv", index=False)
    print(f"  {'gaussian pilot-fraction sweep':34s} {time.time()-t0:6.1f}s")
    return df


def run_gaussian_budget_sweep(reps=1200, pilot_frac=PILOT_FRAC, seed=SEED):
    """Decision rate against total budget: shows the regime in which the
    first-order argument of Proposition 1 governs, and where it does not."""
    rows, t0 = [], time.time()
    for n_total in (2000, 4000, 8000, 12000, 16000, 20000, 30000, 45000):
        n_pilot = max(2, int(round(pilot_frac * n_total)))
        n_eval = n_total - n_pilot
        for (dH, dA) in [(0.02, 0.10), (0.02, 0.02)]:
            for r in range(reps):
                prng = np.random.default_rng([seed, _key(f"bp{n_total}{dH}{dA}"), r])
                pilot = gaussian_pilot(dH, dA, n_pilot, prng)
                for method in ("team", "eig", "decision-diffuse", "oracle"):
                    rng = np.random.default_rng([seed, _key(f"bs{method}{n_total}{dH}{dA}"), r])
                    pm, ps = _gauss_prior(method, dH, dA)
                    res = gaussian_run(method, n_eval, pilot, dH, dA, rng,
                                       tau=TAU, prior_mean=pm, prior_sd=ps)
                    rows.append(dict(n_total=n_total, method=method, rep=r,
                                     true_dH=dH, true_dA=dA,
                                     decision=res["decision"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rows_gaussian_budget.csv", index=False)
    print(f"  {'gaussian budget sweep':34s} {time.time()-t0:6.1f}s")
    return df


def run_gaussian_power(targets=(0.70, 0.80), reps=600, pilot_frac=PILOT_FRAC,
                       seed=SEED):
    """Total measurements required to reach each pre-specified power target."""
    ns = [1000, 2000, 4000, 6000, 8000, 12000, 16000, 20000, 26000, 32000,
          40000, 52000, 64000, 80000, 100000, 130000, 170000]
    rows, t0 = [], time.time()
    for (dH, dA) in GAUSS_GRID:
        reached = {m: {t: np.nan for t in targets}
                   for m in ("team", "eig", "decision-diffuse", "oracle")}
        for n_total in ns:
            n_pilot = max(2, int(round(pilot_frac * n_total)))
            n_eval = n_total - n_pilot
            acc = {m: [] for m in reached}
            for r in range(reps):
                prng = np.random.default_rng([seed, _key(f"pwp{dH}{dA}{n_total}"), r])
                pilot = gaussian_pilot(dH, dA, n_pilot, prng)
                for m in reached:
                    rng = np.random.default_rng([seed, _key(f"pw{m}{dH}{dA}{n_total}"), r])
                    pm, ps = _gauss_prior(m, dH, dA)
                    acc[m].append(gaussian_run(m, n_eval, pilot, dH, dA, rng,
                                               tau=TAU, prior_mean=pm,
                                               prior_sd=ps)["decision"])
            for m in reached:
                rate = float(np.mean(acc[m]))
                for t in targets:
                    if np.isnan(reached[m][t]) and rate >= t:
                        reached[m][t] = n_total
        for m in reached:
            rows.append(dict(true_dH=dH, true_dA=dA, method=m,
                             n_for_070=reached[m][0.70], n_for_080=reached[m][0.80]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rows_gaussian_power.csv", index=False)
    print(f"  {'gaussian power targets':34s} {time.time()-t0:6.1f}s")
    return df


if __name__ == "__main__":
    print("PRIMARY EXPERIMENTS")
    run_replay("bottleneck", "bottleneck", REPS_PRIMARY)
    run_replay("balanced", "balanced", REPS_PRIMARY)
    run_replay("null", "null", REPS_PRIMARY)
    run_replay("null_reversed", "null", REPS_PRIMARY, reverse_pilot=True)

    print("\nUNEQUAL COST (primary 5:1, sensitivity 2 and 10)")
    for ratio, reps in ((5.0, REPS_PRIMARY), (2.0, REPS_ALT), (10.0, REPS_ALT)):
        c = {"H": np.full(2, ratio), "A": np.ones(2)}
        run_replay(f"cost{int(ratio)}", "bottleneck", reps, c=c, budget=1.0,
                   methods=("TEAM-Design", "Neyman", "EqualCost", "Oracle"))

    print("\nCOST-ADJUSTED OUTCOME AND MINIMUM MEANINGFUL MARGIN")
    run_replay("costed_raw", "costed", REPS_PRIMARY)
    run_replay("costed_net", "costed", REPS_PRIMARY, price=PRICE)
    run_replay("delta_bot", "bottleneck", REPS_PRIMARY,
               delta_min={"H": DELTA_MIN, "A": DELTA_MIN})

    print("\nBALANCED REGIME vs PILOT SIZE (cost of adaptivity without a bottleneck)")
    for npil in (250, 500, 1000, 2000, 4000):
        run_replay(f"balpil{npil}", "balanced", 10000, n_pilot=npil)

    print("\nGAUSSIAN ACQUISITION")
    run_gaussian()
    run_gaussian(reps=REPS_NULL, grid=GAUSS_NULL, tag="gaussian_null")
    run_gaussian_pilot_sweep()
    run_gaussian_budget_sweep()
    run_gaussian_power()

    print("\nCORRELATION SENSITIVITY (Gaussian copula)")
    for rho in (0.25, 0.50, 0.75):
        for scen in ("bottleneck", "balanced", "null"):
            reps = REPS_NULL if scen == "null" else REPS_ALT
            run_replay(f"rho{int(rho*100)}_{scen}", scen, reps, rho=rho)

    print("\nSAMPLE-SIZE SENSITIVITY")
    for np_ in (250, 500, 1000):
        run_replay(f"npilot{np_}", "bottleneck", REPS_ALT, n_pilot=np_)
    for ne in (1000, 3000, 10000):
        run_replay(f"neval{ne}", "bottleneck", REPS_ALT, n_eval=ne)

    print("\nAll rows written to", OUT)
