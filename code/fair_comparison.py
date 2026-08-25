"""Compare TEAM-Design with Bayesian acquisition at matched validity.

The sequential decision-targeted rule chooses sample sizes from the data and
then reports a fixed-sample bound, so its false-claim rate exceeds the nominal
level and its raw power is not comparable with anyone else's.  This script
equalises validity three ways and records what each one costs:

  size-corrected   calibrate every method's critical value at the
                   least-favourable null so all have exactly 5% false-claim
                   rate, then measure power.  Requires the null distribution,
                   so it is an upper bound on any implementable correction.
  anytime-valid    give the sequential rule a normal-mixture confidence
                   sequence, the standard off-the-shelf fix.
  batch            give the Bayesian utility TEAM-Design's two-stage
                   structure: choose the split from the same pilot, commit,
                   then estimate on held-out measurements.

It also sweeps the stabiliser tau and measures the gap between the minimax
surrogate and the joint-power-optimal allocation.

Run:  python code/fair_comparison.py
"""

from __future__ import annotations

import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from team_design import (GAUSS_N_TOTAL, GAUSS_PILOT_FRAC, gaussian_pilot,
                         gaussian_run)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEED = 20260829
N_TOTAL, PILOT_FRAC = GAUSS_N_TOTAL, GAUSS_PILOT_FRAC
N_PILOT = int(round(PILOT_FRAC * N_TOTAL))
N_EVAL = N_TOTAL - N_PILOT
ALT, NUL = (0.02, 0.10), (0.00, 0.10)      # least-favourable null for the IUT
Z95 = norm.ppf(0.95)
R_NULL, R_ALT, BOOT = 60000, 30000, 400

METHODS = [
    ("team", 0.03, "TEAM-Design"),
    ("bayes-batch", 0.03, "Bayesian decision-targeted, batch"),
    ("decision-diffuse", 0.03, "Bayesian decision-targeted, sequential"),
    ("eig", 0.03, "Parameter-EIG"),
    ("equal", 0.03, "Equal split"),
    ("oracle", 0.03, "Oracle"),
]


def _key(t: str) -> int:
    return int(zlib.crc32(t.encode()) & 0x7FFFFFFF)


def draw(method, tau, dH, dA, reps, stream):
    """Per-replication (est_H, n_H, est_A, n_A). Pilots are shared across
    methods within a replication, so comparisons are paired on the pilot."""
    E = np.empty((reps, 4))
    prior = (0.0, 0.0) if method.startswith("decision") else None
    for r in range(reps):
        pil = gaussian_pilot(dH, dA, N_PILOT,
                             np.random.default_rng([SEED, _key(f"P{stream}{dH}{dA}"), r]))
        res = gaussian_run(method, N_EVAL, pil, dH, dA,
                           np.random.default_rng(
                               [SEED, _key(f"M{stream}{method}{tau}{dH}{dA}"), r]),
                           tau=tau, prior_mean=prior, prior_sd=10.0)
        E[r] = [res["est_H"], res["nH"], res["est_A"], res["nA"]]
    return E


def minz(E):
    return np.minimum(E[:, 0] * np.sqrt(E[:, 1]), E[:, 2] * np.sqrt(E[:, 3]))


def boot_se(sa, sn, rng):
    v = np.empty(BOOT)
    for b in range(BOOT):
        c = np.quantile(sn[rng.integers(0, len(sn), len(sn))], 0.95)
        v[b] = (sa[rng.integers(0, len(sa), len(sa))] > c).mean()
    return float(v.std(ddof=1))


def cs_lcb(xbar, n, rho, alpha=0.05):
    """One-sided normal-mixture confidence sequence, unit observation variance."""
    return xbar - np.sqrt(2 * (n * rho + 1) / (n ** 2 * rho)
                          * np.log(np.sqrt(n * rho + 1) / alpha))


# --------------------------------------------------------------------------
rng = np.random.default_rng(7)
rows, store = [], {}
print(f"R_null={R_NULL:,}  R_alt={R_ALT:,}  bootstrap={BOOT}\n")
print(f"{'method':40s} {'power':>7s} {'size':>6s} {'crit':>6s} {'size-corr':>11s} {'share':>6s}")
for method, tau, label in METHODS:
    t0 = time.time()
    En, Ea = draw(method, tau, *NUL, R_NULL, "n"), draw(method, tau, *ALT, R_ALT, "a")
    store[method] = (En, Ea)
    sn, sa = minz(En), minz(Ea)
    c = float(np.quantile(sn, 0.95))
    row = dict(method=method, tau=tau, label=label,
               raw_power=float((sa > Z95).mean()), raw_size=float((sn > Z95).mean()),
               crit=c, size_corrected=float((sa > c).mean()),
               se=boot_se(sa, sn, rng), share=float(np.mean(Ea[:, 1] / N_EVAL)),
               R_null=R_NULL, R_alt=R_ALT)
    rows.append(row)
    print(f"{label:40s} {100*row['raw_power']:6.1f}% {100*row['raw_size']:5.1f}% {c:6.3f} "
          f"{100*row['size_corrected']:8.1f}% (±{100*row['se']:.1f}) {row['share']:6.2f}"
          f"   [{time.time()-t0:.0f}s]")

# ---- anytime-valid correction of the sequential rule ----------------------
En, Ea = store["decision-diffuse"]
best = None
for rho in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
    dec = lambda E: ((cs_lcb(E[:, 0], E[:, 1], rho) > 0)
                     & (cs_lcb(E[:, 2], E[:, 3], rho) > 0)).mean()
    pa, pn = float(dec(Ea)), float(dec(En))
    if pn <= 0.05 and (best is None or pa > best[1]):
        best = (rho, pa, pn)
rows.append(dict(method="anytime-valid", tau=np.nan,
                 label="Bayesian sequential, anytime-valid bound",
                 raw_power=best[1], raw_size=best[2], crit=np.nan,
                 size_corrected=best[1], se=float(np.sqrt(best[1]*(1-best[1])/R_ALT)),
                 share=float(np.mean(Ea[:, 1] / N_EVAL)), R_null=R_NULL, R_alt=R_ALT))
print(f"\n{'Bayesian sequential + anytime-valid bound':40s} {100*best[1]:6.1f}% "
      f"{100*best[2]:5.1f}%   (best rho = {best[0]:.0e})")

pd.DataFrame(rows).to_csv(OUT / "rows_fair.csv", index=False)

# ---- stabiliser sweep ----------------------------------------------------
print("\nSTABILISER SWEEP (TEAM-Design)")
trows = []
for tau in (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.10):
    En, Ea = draw("team", tau, *NUL, 20000, "tn"), draw("team", tau, *ALT, 20000, "ta")
    sn, sa = minz(En), minz(Ea)
    c = float(np.quantile(sn, 0.95))
    trows.append(dict(tau=tau, raw_power=float((sa > Z95).mean()),
                      raw_size=float((sn > Z95).mean()),
                      size_corrected=float((sa > c).mean()),
                      share=float(np.mean(Ea[:, 1] / N_EVAL))))
    print(f"   tau={tau:6.4f}  power {100*trows[-1]['raw_power']:5.1f}%  "
          f"size {100*trows[-1]['raw_size']:4.1f}%  "
          f"size-corr {100*trows[-1]['size_corrected']:5.1f}%  share {trows[-1]['share']:.2f}")
pd.DataFrame(trows).to_csv(OUT / "rows_tau.csv", index=False)

# ---- minimax surrogate vs joint-power-optimal allocation ------------------
dH, dA = ALT
frac = np.linspace(0.02, 0.98, 4801)
power = norm.cdf(dH * np.sqrt(frac * N_EVAL) - Z95) * norm.cdf(dA * np.sqrt((1 - frac) * N_EVAL) - Z95)
f_pow = float(frac[int(np.argmax(power))])
f_mmx = (1 / dH ** 2) / ((1 / dH ** 2) + (1 / dA ** 2))
f_stab = (1 / (dH ** 2 + 0.03 ** 2)) / ((1 / (dH ** 2 + 0.03 ** 2)) + (1 / (dA ** 2 + 0.03 ** 2)))
interp = lambda f: float(np.interp(f, frac, power))
pd.DataFrame([dict(split_power_optimal=f_pow, power_at_optimal=power.max(),
                   split_minimax=f_mmx, power_at_minimax=interp(f_mmx),
                   split_stabilised=f_stab, power_at_stabilised=interp(f_stab))]
             ).to_csv(OUT / "rows_surrogate.csv", index=False)
print(f"\nSURROGATE GAP at {ALT}")
print(f"   joint-power optimal split {f_pow:.3f} -> {100*power.max():.1f}%")
print(f"   minimax surrogate  split {f_mmx:.3f} -> {100*interp(f_mmx):.1f}%")
print(f"   stabilised (tau=.03)split {f_stab:.3f} -> {100*interp(f_stab):.1f}%")
