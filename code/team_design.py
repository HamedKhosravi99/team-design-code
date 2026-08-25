"""TEAM-Design: core library.

Implements the specification in Appendix C of the manuscript exactly:
the two-stratum data-generating processes, the pilot fit, every allocation
method, the selective-replay estimator, and the two-margin decision rule.

Nothing here reads or writes results; run_experiments.py drives it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

Z95 = norm.ppf(0.95)  # one-sided 95% lower bound

# ---------------------------------------------------------------------------
# Appendix C.2: synthetic data-generating processes
# ---------------------------------------------------------------------------
SCENARIOS = {
    # Primary one-bottleneck specification, Equation (dgp-primary).
    "bottleneck": dict(pT=(0.70, 0.78), pH=(0.55, 0.85), pA=(0.60, 0.56)),
    # Balanced-endpoint specification: T and H unchanged, A replaced.
    "balanced": dict(pT=(0.70, 0.78), pH=(0.55, 0.85), pA=(0.72, 0.68)),
    # Boundary-null specification: T replaced, H and A as in the primary DGP.
    "null": dict(pT=(0.66, 0.74), pH=(0.55, 0.85), pA=(0.60, 0.56)),
    # Cost-adjusted specification: the same success probabilities as the primary
    # DGP, plus the engineer time each arm consumes.  With price = 0 the outcome
    # is task success; with price > 0 it is success net of engineer time.
    "costed": dict(pT=(0.70, 0.78), pH=(0.55, 0.85), pA=(0.60, 0.56)),
}

# Engineer minutes per task by arm.  The deployed workflow still needs a person
# to inspect and redirect; agent-only work needs none.
MINUTES = {"costed": dict(T=20.0, H=45.0, A=0.0)}

NO_DELTA = {"H": 0.0, "A": 0.0}


def _shift(scenario, price):
    """Per-arm constant subtracted from the outcome when it is priced."""
    if not price:
        return {"T": 0.0, "H": 0.0, "A": 0.0}
    m = MINUTES[scenario]
    return {k: price * m[k] / 60.0 for k in ("T", "H", "A")}


def true_margins(scenario: str, price: float = 0.0) -> tuple[float, float]:
    """Population margins Delta_H, Delta_A under W ~ Bernoulli(1/2).

    price is the value of one engineer-hour in units of task success.  It shifts
    each arm by a constant, so it moves the margins and leaves every variance
    unchanged.
    """
    s = SCENARIOS[scenario]
    z = _shift(scenario, price)
    vT = 0.5 * (s["pT"][0] + s["pT"][1]) - z["T"]
    vH = 0.5 * (s["pH"][0] + s["pH"][1]) - z["H"]
    vA = 0.5 * (s["pA"][0] + s["pA"][1]) - z["A"]
    return vT - vH, vT - vA


def true_residual_second_moments(scenario: str) -> dict[str, np.ndarray]:
    """s_j(w) = Var(Y_j | W = w) for the oracle allocation (m_j = mu_j)."""
    s = SCENARIOS[scenario]
    out = {}
    for j, key in (("H", "pH"), ("A", "pA")):
        p = np.asarray(s[key], dtype=float)
        out[j] = p * (1.0 - p)
    return out


def true_kappa(scenario: str) -> dict[str, float]:
    """Design-independent part of the score variance, at the true nuisances.

    kappa_j = Var{T - mu_j(W)}, since the oracle predictor has zero bias.
    """
    s = SCENARIOS[scenario]
    pT = np.asarray(s["pT"], dtype=float)
    out = {}
    for j, key in (("H", "pH"), ("A", "pA")):
        pj = np.asarray(s[key], dtype=float)
        within = float(np.mean(pT * (1.0 - pT)))       # E[Var(T | W)]
        between = float(np.var(pT - pj))               # Var(E[T - mu_j | W])
        out[j] = within + between
    return out


def oracle_objective(scenario: str, tau: float, price: float = 0.0,
                     delta_min=None):
    """u_j and kappa_j/d_j^2 for the oracle, i.e. the TEAM objective evaluated
    at the true margins and true residual second moments.

    The stabilised d_j^2 of Equation (stabilized) is retained: it is part of the
    objective, not part of the pilot.  This matters under the boundary null,
    where Delta_H is exactly zero and the unstabilised objective is infinite for
    every design.
    """
    s = true_residual_second_moments(scenario)
    k = true_kappa(scenario)
    dm = delta_min or NO_DELTA
    dH, dA = true_margins(scenario, price)
    d2 = {"H": max(dH - dm["H"], 0.0) ** 2 + tau ** 2,
          "A": max(dA - dm["A"], 0.0) ** 2 + tau ** 2}
    u = {j: s[j] / d2[j] for j in ("H", "A")}
    kd = {j: k[j] / d2[j] for j in ("H", "A")}
    return u, kd


def draw(scenario: str, n: int, rng: np.random.Generator, rho: float = 0.0,
         price: float = 0.0):
    """Draw (W, T, H, A).

    rho = 0 uses the transparent independent-Bernoulli generator.  rho > 0 uses
    the Gaussian-copula generator of Appendix C.2: a trivariate normal with
    pairwise correlation rho, thresholded to reproduce identical Bernoulli
    marginals.
    """
    s = SCENARIOS[scenario]
    W = rng.integers(0, 2, size=n)
    pT = np.asarray(s["pT"])[W]
    pH = np.asarray(s["pH"])[W]
    pA = np.asarray(s["pA"])[W]
    if rho == 0.0:
        T = (rng.random(n) < pT).astype(float)
        H = (rng.random(n) < pH).astype(float)
        A = (rng.random(n) < pA).astype(float)
    else:
        cov = np.full((3, 3), rho, dtype=float)
        np.fill_diagonal(cov, 1.0)
        Z = rng.multivariate_normal(np.zeros(3), cov, size=n)
        # threshold so that P(Y = 1) = p exactly, preserving the marginals
        T = (Z[:, 0] > norm.ppf(1.0 - pT)).astype(float)
        H = (Z[:, 1] > norm.ppf(1.0 - pH)).astype(float)
        A = (Z[:, 2] > norm.ppf(1.0 - pA)).astype(float)
    if price:
        z = _shift(scenario, price)
        T, H, A = T - z["T"], H - z["H"], A - z["A"]
    return W, T, H, A


# ---------------------------------------------------------------------------
# Pilot fit (Algorithm 1, line 1)
# ---------------------------------------------------------------------------
@dataclass
class Pilot:
    """Everything the acquisition rule may use, fitted on the pilot only."""

    m: dict[str, np.ndarray]       # m_j(w), fitted baseline means by stratum
    s: dict[str, np.ndarray]       # s_j(w), residual second moments by stratum
    delta: dict[str, float]        # pilot margins
    kappa: dict[str, float]        # design-independent variance part
    reversed_: bool = False

    def d2(self, j: str, tau: float, delta_min=None) -> float:
        """Stabilised endpoint difficulty, Equation (stabilized).

        delta_min is the pre-specified minimum meaningful margin: the design
        targets the distance from delta_min, not the distance from zero.
        """
        dm = (delta_min or NO_DELTA)[j]
        return max(self.delta[j] - dm, 0.0) ** 2 + tau ** 2


def fit_pilot(W, T, H, A, reverse: bool = False) -> Pilot:
    """Fit stratum baseline means, residual second moments, and pilot margins.

    reverse implements the deliberate misspecification of Appendix C.7: the
    estimated residual second moments and the fitted baseline means are
    exchanged across strata, before any replay probability is chosen.
    """
    m, s, delta, kappa = {}, {}, {}, {}
    for j, Y in (("H", H), ("A", A)):
        mj = np.empty(2)
        sj = np.empty(2)
        for w in (0, 1):
            mask = W == w
            mj[w] = Y[mask].mean()
            sj[w] = ((Y[mask] - mj[w]) ** 2).mean()
        if reverse:
            mj = mj[::-1].copy()
            sj = sj[::-1].copy()
        m[j] = mj
        s[j] = sj
        delta[j] = float(T.mean() - Y.mean())
        # Design-free part of the score variance.  Writing the score as
        # (T - Y_j) + (1 - R_j/q_j)(Y_j - m_j), the second term has conditional
        # mean zero given (W, T, Y_j), so Var(psi_j) = Var(T - Y_j) + E[s_j/q_j]
        # - E[s_j] and therefore kappa_j = Var(T - Y_j) - E[s_j].  Using
        # Var(T - m_j(W)) instead is only correct for a well-specified predictor.
        kappa[j] = float((T - Y).var() - sj[W].mean())
    return Pilot(m=m, s=s, delta=delta, kappa=kappa, reversed_=reverse)


# ---------------------------------------------------------------------------
# Allocation methods (Appendix C.4)
# ---------------------------------------------------------------------------
def _clip(q, q_min):
    return np.clip(q, q_min, 1.0)


def _bisect_scale(cost_fn, budget, lo=1e-12, hi=1e12, iters=200):
    """Find the multiplier making expected cost equal the budget.

    cost_fn must be non-increasing in its argument.
    """
    if cost_fn(hi) > budget:      # even the cheapest design overruns: floors bind
        return hi
    if cost_fn(lo) < budget:      # even the richest design underruns: ceilings bind
        return lo
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if cost_fn(mid) > budget:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


def team_design_alloc(u, kappa_over_d2, c, budget, q_min, n_lambda=201,
                      bisect_iters=100):
    """TEAM-Design allocation, Algorithm 1 lines 3-5.

    u, c are dicts keyed 'H'/'A' of per-stratum arrays; the pool is an equal
    mixture over the two strata (W ~ Bernoulli(1/2)), so stratum averages are
    plain means.  The lambda search and the budget bisection are vectorised
    over the whole lambda grid at once.  Returns q per stratum, the chosen
    lambda_H, the attained minimax objective, and the two endpoint objectives.
    """
    lam_H = np.linspace(0.0, 1.0, n_lambda)[:, None]        # (L, 1)
    lam_A = 1.0 - lam_H
    uH, uA = u["H"][None, :], u["A"][None, :]               # (1, S)
    cH, cA = c["H"][None, :], c["A"][None, :]

    def q_of(eta):                                          # eta: (L, 1)
        qH = np.clip(np.sqrt(lam_H * uH / (eta * cH)), q_min, 1.0)
        qA = np.clip(np.sqrt(lam_A * uA / (eta * cA)), q_min, 1.0)
        return qH, qA

    lo = np.full((n_lambda, 1), 1e-12)
    hi = np.full((n_lambda, 1), 1e12)
    for _ in range(bisect_iters):
        mid = np.sqrt(lo * hi)
        qH, qA = q_of(mid)
        cost = (cH * qH + cA * qA).mean(axis=1, keepdims=True)
        over = cost > budget            # cost is non-increasing in eta
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)

    qH, qA = q_of(np.sqrt(lo * hi))
    objH = kappa_over_d2["H"] + (uH / qH).mean(axis=1)
    objA = kappa_over_d2["A"] + (uA / qA).mean(axis=1)
    val = np.maximum(objH, objA)
    i = int(np.argmin(val))
    return ({"H": qH[i], "A": qA[i]}, float(lam_H[i, 0]), float(val[i]),
            {"H": float(objH[i]), "A": float(objA[i])})


def neyman_alloc(s_hat, c, budget, q_min):
    """Variance-only Neyman: q_j(w) proportional to sqrt(s_j(w) / c_j(w))."""

    def q_of(alpha):
        return {j: _clip(np.sqrt(s_hat[j] / c[j]) / alpha, q_min) for j in ("H", "A")}

    def cost(alpha):
        q = q_of(alpha)
        return float(np.mean(c["H"] * q["H"] + c["A"] * q["A"]))

    alpha = _bisect_scale(cost, budget)
    return q_of(alpha)


def uniform_alloc(c, budget, q_min):
    """Constant replay probability, identical for both baselines."""

    def q_of(alpha):
        v = _clip(np.full(2, 1.0 / alpha), q_min)
        return {"H": v, "A": v.copy()}

    def cost(alpha):
        q = q_of(alpha)
        return float(np.mean(c["H"] * q["H"] + c["A"] * q["A"]))

    alpha = _bisect_scale(cost, budget)
    return q_of(alpha)


def equal_cost_split_alloc(c, budget, q_min):
    """Split the budget equally in cost between the two baselines."""
    return {
        j: _clip(np.full(2, (budget / 2.0) / float(np.mean(c[j]))), q_min)
        for j in ("H", "A")
    }


# ---------------------------------------------------------------------------
# Selective replay, estimator, and the two-margin decision
# ---------------------------------------------------------------------------
def replay_and_estimate(W, T, H, A, q, m, c, rng, delta_min=None):
    """Sample replay indicators, form the scores, and test both margins.

    Implements Equation (score); the replay probability is recorded and used in
    the estimator, so the target is preserved for any pilot predictor.
    """
    out = {}
    scores = {}
    Y = {"H": H, "A": A}
    n = len(W)
    total_cost = 0.0
    for j in ("H", "A"):
        qi = q[j][W]
        R = (rng.random(n) < qi).astype(float)
        mi = m[j][W]
        psi = (T - mi) - (R / qi) * (Y[j] - mi)
        scores[j] = psi
        est = float(psi.mean())
        se = float(psi.std(ddof=1) / np.sqrt(n))
        out[f"delta_{j}"] = est
        out[f"se_{j}"] = se
        out[f"lcb_{j}"] = est - Z95 * se
        out[f"nreplay_{j}"] = float(R.sum())
        out[f"qbar_{j}"] = float(qi.mean())
        total_cost += float((c[j][W] * R).sum())
    dm = delta_min or NO_DELTA
    out["cov_HA"] = float(np.cov(scores["H"], scores["A"])[0, 1] / n)
    out["realized_cost"] = total_cost / n
    out["decision"] = float(out["lcb_H"] > dm["H"] and out["lcb_A"] > dm["A"])
    return out


# ---------------------------------------------------------------------------
# The Gaussian study's budget, kept here so the sweep and the figure cannot
# disagree about the pilot size.
GAUSS_N_TOTAL, GAUSS_PILOT_FRAC = 20_000, 0.10


def gaussian_pilot_se(n_total=GAUSS_N_TOTAL, pilot_frac=GAUSS_PILOT_FRAC,
                      sigma=1.0) -> float:
    """Standard error of one margin from the shared pilot: n_total*pilot_frac
    measurements split evenly (see gaussian_pilot) at observation variance
    sigma^2.  This is the 0.032 Appendix C.13 marks as the stabiliser's scale."""
    n_pilot = int(round(pilot_frac * n_total))
    return sigma / np.sqrt(max(1, n_pilot // 2))


# Appendix C.5: Gaussian two-comparison acquisition experiment
# ---------------------------------------------------------------------------
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(21)
_GH_W = _GH_W / _GH_W.sum()


def _decision_loss(mH, sH, mA, sA):
    """Posterior 0-1 decision loss for the event {Delta_H > 0, Delta_A > 0}."""
    p = norm.cdf(mH / sH) * norm.cdf(mA / sA)
    return np.minimum(p, 1.0 - p)


def decision_targeted_batch(prec, mean, batch):
    """One greedy step of decision-targeted Bayesian acquisition.

    Returns the endpoint whose batch allocation minimises the expected
    posterior 0-1 decision loss for {Delta_H > 0, Delta_A > 0}, evaluated by
    Gauss-Hermite quadrature over the predictive law of the posterior mean.
    """
    best_j, best_val = None, np.inf
    for j in ("H", "A"):
        k = "H" if j == "H" else "A"
        other = "A" if j == "H" else "H"
        new_prec = prec[k] + batch
        # posterior mean is a martingale; its predictive sd is the sd reduction
        shift_sd = np.sqrt(max(1.0 / prec[k] - 1.0 / new_prec, 0.0))
        m_draws = mean[k] + shift_sd * _GH_X
        s_new = 1.0 / np.sqrt(new_prec)
        s_oth = 1.0 / np.sqrt(prec[other])
        if j == "H":
            loss = _decision_loss(m_draws, s_new, mean[other], s_oth)
        else:
            loss = _decision_loss(mean[other], s_oth, m_draws, s_new)
        val = float(np.dot(_GH_W, loss))
        if val < best_val:
            best_val, best_j = val, j
    return best_j


def gaussian_pilot(dH, dA, n_pilot, rng):
    """The shared pilot: one draw per replication, split evenly, seen by every
    method (Appendix C.4, "Every method receives the same pilot")."""
    half = max(1, n_pilot // 2)
    return dict(mH=float(rng.normal(dH, 1.0, size=half).mean()),
                mA=float(rng.normal(dA, 1.0, size=half).mean()),
                nH=half, nA=half, prec=float(half))


def _fixed_split(method, n_eval, pilot, dH, dA, tau):
    """Two-stage methods: choose the split, then never look at the data again."""
    if method in ("equal", "eig"):
        frac = 0.5                       # symmetric parameter-EIG, Proposition 3
    elif method == "oracle":
        wH, wA = 1.0 / (dH ** 2 + tau ** 2), 1.0 / (dA ** 2 + tau ** 2)
        frac = wH / (wH + wA)
    elif method == "team":
        wH = 1.0 / (max(pilot["mH"], 0.0) ** 2 + tau ** 2)
        wA = 1.0 / (max(pilot["mA"], 0.0) ** 2 + tau ** 2)
        frac = wH / (wH + wA)
    else:
        raise ValueError(method)
    nH = int(round(n_eval * frac))
    nH = max(1, min(n_eval - 1, nH))
    return nH, n_eval - nH


def _decision_acquire(n_eval, pilot, dH, dA, rng, prior_mean, prior_sd, batch_frac):
    """Decision-targeted Bayesian acquisition, started from the shared pilot.

    Sequential by construction: it spends the evaluation budget in batches and
    keeps what it measures, so its final counts are data dependent.
    """
    pm = prior_mean if prior_mean is not None else (0.0, 0.0)
    p0 = 1.0 / prior_sd ** 2
    # posterior after the shared pilot
    sums = {"H": pilot["mH"] * pilot["nH"], "A": pilot["mA"] * pilot["nA"]}
    counts = {"H": pilot["nH"], "A": pilot["nA"]}
    prior_m = {"H": float(pm[0]), "A": float(pm[1])}
    prec = {j: p0 + counts[j] for j in ("H", "A")}
    mean = {j: (p0 * prior_m[j] + sums[j]) / prec[j] for j in ("H", "A")}
    # the evaluation stream is separate from the pilot
    esum = {"H": 0.0, "A": 0.0}
    ecount = {"H": 0, "A": 0}
    batch = max(1, int(round(batch_frac * n_eval)))
    spent = 0
    while spent < n_eval:
        b = min(batch, n_eval - spent)
        j = decision_targeted_batch(prec, mean, b)
        x = rng.normal(dH if j == "H" else dA, 1.0, size=b)
        esum[j] += float(x.sum())
        ecount[j] += b
        sums[j] += float(x.sum())
        counts[j] += b
        prec[j] = p0 + counts[j]
        mean[j] = (p0 * prior_m[j] + sums[j]) / prec[j]
        spent += b
    # guarantee both endpoints are measurable; move one batch if starved
    for j, o in (("H", "A"), ("A", "H")):
        if ecount[j] == 0:
            take = min(batch, ecount[o] - 1)
            ecount[j] += take
            ecount[o] -= take
            esum[j] += float(rng.normal(dH if j == "H" else dA, 1.0, size=take).sum())
            esum[o] -= esum[o] * take / (ecount[o] + take)
    return ecount["H"], ecount["A"], esum["H"], esum["A"]


_GHX, _GHW = np.polynomial.hermite.hermgauss(41)
_GHW = _GHW / np.sqrt(np.pi)


def bayes_batch_split(pilot, n_eval, prior_sd=10.0, n_grid=97, alpha=0.05):
    """Decision-targeted Bayesian BATCH design.

    Chooses the split maximising the expected posterior probability that both
    held-out one-sided bounds clear zero, integrating over the pilot posterior
    by Gauss-Hermite quadrature.  This is the two-stage counterpart of the
    sequential rule: it optimises the same decision-theoretic utility, but
    commits to the allocation before any evaluation measurement is taken, so
    the resulting fixed-sample bounds are exact.
    """
    z = norm.ppf(1 - alpha)
    frac = np.linspace(0.02, 0.98, n_grid)
    p0 = 1.0 / prior_sd ** 2
    per = []
    for m, n_pil, take in ((pilot["mH"], pilot["nH"], frac),
                           (pilot["mA"], pilot["nA"], 1.0 - frac)):
        prec = p0 + n_pil
        post_m, post_s = (n_pil * m) / prec, 1.0 / np.sqrt(prec)
        mu = post_m + post_s * np.sqrt(2.0) * _GHX
        per.append(_GHW @ norm.cdf(np.outer(mu, np.sqrt(take * n_eval)) - z))
    f = float(frac[int(np.argmax(per[0] * per[1]))])
    nH = max(1, min(n_eval - 1, int(round(f * n_eval))))
    return nH, n_eval - nH


def gaussian_run(method, n_eval, pilot, dH, dA, rng, tau=0.03,
                 prior_mean=None, prior_sd=10.0, batch_frac=0.05):
    """One replication of the Gaussian study: allocate, measure, decide.

    Two-stage methods estimate from a held-out evaluation sample, so their
    one-sided bounds are exact.  Decision-targeted acquisition estimates from
    the adaptively collected sample, which is why its null behaviour is
    reported alongside its power.
    """
    if method == "bayes-batch":
        nH, nA = bayes_batch_split(pilot, n_eval, prior_sd=10.0)
        sH = float(rng.normal(dH, 1.0, size=nH).sum())
        sA = float(rng.normal(dA, 1.0, size=nA).sum())
    elif method.startswith("decision"):
        nH, nA, sH, sA = _decision_acquire(n_eval, pilot, dH, dA, rng,
                                           prior_mean, prior_sd, batch_frac)
    else:
        nH, nA = _fixed_split(method, n_eval, pilot, dH, dA, tau)
        sH = float(rng.normal(dH, 1.0, size=nH).sum())
        sA = float(rng.normal(dA, 1.0, size=nA).sum())
    xH, xA = sH / nH, sA / nA
    lH = xH - Z95 / np.sqrt(nH)
    lA = xA - Z95 / np.sqrt(nA)
    return dict(nH=int(nH), nA=int(nA), est_H=xH, est_A=xA, lcb_H=lH, lcb_A=lA,
                decision=float(lH > 0 and lA > 0))
