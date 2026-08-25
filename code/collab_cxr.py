"""Real-data study: which expensive radiologist reads should we purchase?

Collab-CXR (OSF z7apq) records radiologists reading historical chest X-rays under
four information environments.  Two releases supply matched potential outcomes on
the same radiologist and the same case.  Design 2 is the primary one: 33
radiologists each read the same 60 cases under all four environments across four
sessions.  Design 3 replicates it: 35 radiologists read the same 50 cases twice,
once without AI and once with it.

Note on identifiers.  In Design 2 uid_clean encodes radiologist AND session, so
grouping on it destroys the repeated-measures structure.  experiment_id is the
person in both designs and is what we group and cluster on.

For a radiologist r and case i we score a read by its Brier reward on the
five-expert reference label, averaged over the AI-scored top-level pathologies:

    Y_H  unaided read            (radiologist alone)
    Y_T  AI-assisted read        (the deployed workflow)
    Y_A  the AI prediction       (free on every case)

The deployment question needs both margins positive:

    Delta_H = E[Y_T - Y_H]   workflow versus radiologist alone
    Delta_A = E[Y_T - Y_A]   workflow versus AI alone

Running the AI is free, but radiologist time is not, so we hide the historical
reads and pay to reveal them.  The structure is asymmetric and that is the point:
a T-read informs BOTH margins, an H-read informs only Delta_H.  Writing v_j for
the conditional residual variance of Y_j and d_j for the stabilised margin,

    J_H = E[v_T/q_T + v_H/q_H] / d_H^2 ,     J_A = E[v_T/q_T] / d_A^2 ,

and TEAM-Design minimises max(J_H, J_A) subject to expected radiologist time.

Run:  python code/collab_cxr.py
"""

from __future__ import annotations

import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "data_public.txt.gz"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEED = 20260829
Z95 = norm.ppf(0.95)
TAU = 0.01           # stabiliser, on the scale of the pilot SE for these margins
Q_MIN = 0.05          # below ~0.05 the inverse-probability weights dominate
N_REPS = 300
PILOT_FRAC = 0.25
BUDGETS = (0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00)   # all clear of the floor
DROP = ["106_abnormal", "78_support_device_hardware"]
STRATA = {"no_history": ("NIN_NAI", "NIN_AI"), "with_history": ("IN_NAI", "IN_AI")}
DESIGNS = (2, 3)


def _key(t: str) -> int:
    return int(zlib.crc32(t.encode()) & 0x7FFFFFFF)


# ---------------------------------------------------------------------------
def build(stratum: str, design: int) -> pd.DataFrame:
    """One row per matched (radiologist, case): both potential outcomes, the
    free AI outcome, the covariates visible before buying a read, and the cost."""
    tag_h, tag_t = STRATA[stratum]
    cols = ["experiment_id", "design", "patient_id", "pathology", "treatment", "level",
            "probability", "active_time", "alg_pred", "gt_binary_simple_us"]
    d = pd.read_csv(DATA, sep="\t", compression="gzip", usecols=cols, low_memory=False)
    d = d[(d.design == design) & (d.level == 0) & (~d.pathology.isin(DROP))
          & d.alg_pred.notna() & d.gt_binary_simple_us.notna()
          & d.probability.notna() & d.treatment.isin([tag_h, tag_t])].copy()
    d["reward"] = 1.0 - (d.probability - d.gt_binary_simple_us) ** 2
    d["reward_ai"] = 1.0 - (d.alg_pred - d.gt_binary_simple_us) ** 2

    # AI predictions are the only case-level signal available before a read
    ai = (d[d.treatment == tag_t]
          .pivot_table(index="patient_id", columns="pathology", values="alg_pred")
          .add_prefix("ai_"))
    ai["ai_mean"] = ai.mean(axis=1)
    ai["ai_spread"] = ai.max(axis=1) - ai.min(axis=1)
    ai["ai_uncertainty"] = (0.5 - (ai.filter(like="ai_").iloc[:, :2] - 0.5).abs()).mean(axis=1)

    rd = (d.groupby(["experiment_id", "patient_id", "treatment"], as_index=False)
            .agg(reward=("reward", "mean"), reward_ai=("reward_ai", "mean"),
                 secs=("active_time", "first")))
    w = rd.pivot_table(index=["experiment_id", "patient_id"], columns="treatment",
                       values=["reward", "reward_ai", "secs"])
    out = pd.DataFrame({
        "Y_H": w[("reward", tag_h)], "Y_T": w[("reward", tag_t)],
        "Y_A": w[("reward_ai", tag_t)],
        "c_H": w[("secs", tag_h)], "c_T": w[("secs", tag_t)],
    }).dropna().reset_index()
    out = out.merge(ai.reset_index(), on="patient_id", how="left")
    # reader-level workload proxy, known before the read is purchased
    out["reader_secs"] = out.groupby("experiment_id").c_T.transform("mean")
    return out


FEATURES = ["ai_mean", "ai_spread", "ai_uncertainty", "reader_secs"]

# Semi-synthetic regimes.  The real data sits in an already-resolved corner
# (Delta_A decisively negative), so it cannot exercise an allocation rule.  These
# keep every real feature -- covariates, per-case costs, reader and case
# structure, residual heteroskedasticity, within-case correlation -- and move
# only the means, so the margins take prescribed values.
REGIMES = {
    "balanced":   (0.04, 0.04),
    "human_hard": (0.01, 0.08),
    "agent_hard": (0.08, 0.01),
    "boundary":   (0.05, 0.00),
    "fails_agent": (0.05, -0.02),
}


def semisynth(df, dH, dA):
    """Shift each arm by a constant so that (Delta_H, Delta_A) hit their targets.
    Variances, correlations and costs are untouched, since a constant shift
    changes no second moment."""
    out = df.copy()
    vT = float(df.Y_T.mean())
    out["Y_H"] = df.Y_H - df.Y_H.mean() + (vT - dH)
    out["Y_A"] = df.Y_A - df.Y_A.mean() + (vT - dA)
    return out


def _fit(X, y, seed):
    """Cross-fitted conditional mean and residual second moment."""
    m = np.empty(len(y))
    kf = KFold(5, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        g = HistGradientBoostingRegressor(max_depth=3, max_iter=120,
                                          learning_rate=0.08, random_state=seed)
        g.fit(X[tr], y[tr])
        m[te] = g.predict(X[te])
    return m, (y - m) ** 2          # squared residuals, to be modelled directly


def _predict(X_tr, y_tr, X_te, seed):
    g = HistGradientBoostingRegressor(max_depth=3, max_iter=120,
                                      learning_rate=0.08, random_state=seed)
    g.fit(X_tr, y_tr)
    return g.predict(X_te)


# ---------------------------------------------------------------------------
def allocate(method, vH, vT, cH, cT, dH2, dA2, budget, rng, ai_unc):
    """Return (q_H, q_T) meeting the expected radiologist-time budget."""
    n = len(vH)

    def scale(sH, sT):
        """Bisect the multiplier so expected spend equals the budget."""
        lo, hi = 1e-14, 1e14
        for _ in range(50):
            mid = np.sqrt(lo * hi)
            qH = np.clip(np.sqrt(sH / mid), Q_MIN, 1.0)
            qT = np.clip(np.sqrt(sT / mid), Q_MIN, 1.0)
            if np.mean(cH * qH + cT * qT) > budget:
                lo = mid
            else:
                hi = mid
        e = np.sqrt(lo * hi)
        return (np.clip(np.sqrt(sH / e), Q_MIN, 1.0),
                np.clip(np.sqrt(sT / e), Q_MIN, 1.0))

    if method == "uniform":                      # equal weight per unit cost
        f = np.ones(n)
        return scale(f / cH, f / cT)
    if method == "constant-q":                   # same probability on every case
        q = min(1.0, budget / float(np.mean(cH + cT)))
        return np.full(n, max(q, Q_MIN)), np.full(n, max(q, Q_MIN))
    if method == "ai-uncertainty":
        u = ai_unc / max(ai_unc.mean(), 1e-9)
        return scale(u / cH, u / cT)
    if method == "neyman":                       # variance-only, no bottleneck term
        return scale(vH / cH, vT / cT)
    if method == "team":
        best = None
        for lam in np.linspace(0.0, 1.0, 101):
            sH = lam * vH / (dH2 * cH)
            sT = vT * (lam / dH2 + (1.0 - lam) / dA2) / cT
            qH, qT = scale(sH, sT)
            JH = np.mean(vT / qT + vH / qH) / dH2
            JA = np.mean(vT / qT) / dA2
            # Lexicographic minimax.  When one comparison dominates, max(JH, JA)
            # is flat in lambda and every lambda is an optimum of the stated
            # program.  Ranking ties by the slack comparison picks the optimum
            # that also spends the budget; a strict < kept the first candidate,
            # lambda = 0, which sets sH = 0 and collapses q_H to the floor.
            key = (max(JH, JA), min(JH, JA))
            if best is None or key < best[0]:
                best = (key, qH, qT)
        return best[1], best[2]
    raise ValueError(method)


def aipw_scores(Y, M, q, m_hat):
    """Per-unit AIPW contributions; their mean is the held-out estimate."""
    return m_hat + (M / q) * (Y - m_hat)


def cluster_se(psi, reader):
    """Reader-clustered standard error: reads share radiologists, so the
    independent-rows standard error would be optimistic."""
    n = len(psi)
    dev = psi - psi.mean()
    tot = pd.Series(dev).groupby(reader).sum().to_numpy()
    g = len(tot)
    if g < 2:
        return float(dev.std(ddof=1) / np.sqrt(n))
    return float(np.sqrt((tot ** 2).sum() * g / (g - 1)) / n)


# ---------------------------------------------------------------------------
def run(stratum: str, design: int, df=None, tag=None, reps=None, features=None):
    df = build(stratum, design) if df is None else df
    tag = tag or f"d{design}_{stratum}"
    reps = reps or N_REPS
    feats = features or FEATURES
    n_all = len(df)
    truth_H = float((df.Y_T - df.Y_H).mean())
    truth_A = float((df.Y_T - df.Y_A).mean())
    truth_state = (truth_H > 0, truth_A > 0)
    full_cost = float((df.c_H + df.c_T).mean())
    print(f"\n=== {tag} ===  {n_all:,} matched reads, "
          f"{df.experiment_id.nunique()} radiologists, {df.patient_id.nunique()} cases")
    print(f"    full-data Delta_H = {truth_H:+.4f}, Delta_A = {truth_A:+.4f}  "
          f"-> state {truth_state}")
    print(f"    full radiologist time = {full_cost:.0f} s per case-read pair")

    rows = []
    t0 = time.time()
    for rep in range(reps):
        rng = np.random.default_rng([SEED, _key(tag), rep])
        pats = df.patient_id.unique()
        pilot_pats = rng.choice(pats, size=int(round(PILOT_FRAC * len(pats))), replace=False)
        pilot = df[df.patient_id.isin(pilot_pats)]
        pool = df[~df.patient_id.isin(pilot_pats)]
        if len(pool) < 50 or len(pilot) < 50:
            continue

        Xp, Xe = pilot[feats].to_numpy(), pool[feats].to_numpy()
        # nuisances fitted on the pilot only, then applied to the evaluation pool
        mH_p, r2H = _fit(Xp, pilot.Y_H.to_numpy(), SEED + rep)
        mT_p, r2T = _fit(Xp, pilot.Y_T.to_numpy(), SEED + rep)
        mH = _predict(Xp, pilot.Y_H.to_numpy(), Xe, SEED + rep)
        mT = _predict(Xp, pilot.Y_T.to_numpy(), Xe, SEED + rep)
        vH = np.clip(_predict(Xp, r2H, Xe, SEED + rep + 7), 1e-6, None)
        vT = np.clip(_predict(Xp, r2T, Xe, SEED + rep + 7), 1e-6, None)

        # The Chernoff transport uses the SIGNED distance to each boundary, so a
        # decisively negative margin is far from its boundary, not urgent.  tau is
        # set to the pilot's own standard error, the scale at which the pilot
        # cannot resolve the margin (Appendix: stabiliser sweep).
        gH = (pilot.Y_T - pilot.Y_H).to_numpy()
        gA = (pilot.Y_T - pilot.Y_A).to_numpy()
        pH, pA = float(gH.mean()), float(gA.mean())
        tauH = float(gH.std(ddof=1) / np.sqrt(len(gH)))
        tauA = float(gA.std(ddof=1) / np.sqrt(len(gA)))
        dH2 = pH ** 2 + tauH ** 2
        dA2 = pA ** 2 + tauA ** 2

        cH, cT = pool.c_H.to_numpy(), pool.c_T.to_numpy()
        reader_id = pool.experiment_id.to_numpy()
        YH, YT, YA = pool.Y_H.to_numpy(), pool.Y_T.to_numpy(), pool.Y_A.to_numpy()
        VA = float(YA.mean())                       # AI is free on every case
        unit_full = float((cH + cT).mean())

        for frac in BUDGETS:
            budget = frac * unit_full
            for method in ("team", "neyman", "uniform", "constant-q", "ai-uncertainty"):
                qH, qT = allocate(method, vH, vT, cH, cT, dH2, dA2, budget, rng,
                                  pool.ai_uncertainty.to_numpy())
                arng = np.random.default_rng([SEED, _key(tag + method), rep, int(frac * 100)])
                MH = (arng.random(len(qH)) < qH).astype(float)
                MT = (arng.random(len(qT)) < qT).astype(float)
                psiH = aipw_scores(YH, MH, qH, mH)
                psiT = aipw_scores(YT, MT, qT, mT)
                dH_i, dA_i = psiT - psiH, psiT - YA
                est_H, est_A = float(dH_i.mean()), float(dA_i.mean())
                seH = cluster_se(dH_i, reader_id)
                seA = cluster_se(dA_i, reader_id)
                lcbH, lcbA = est_H - Z95 * seH, est_A - Z95 * seA
                rows.append(dict(
                    design=design, stratum=stratum, tag=tag, rep=rep, budget_frac=frac, method=method,
                    est_H=est_H, est_A=est_A, se_H=seH, se_A=seA,
                    err_H=est_H - truth_H, err_A=est_A - truth_A,
                    correct_state=float((est_H > 0, est_A > 0) == truth_state),
                    beats_both=float(lcbH > 0 and lcbA > 0),
                    detect_H=float(lcbH > 0),
                    rules_out_A=float(est_A + Z95 * seA < 0),
                    spend=float(np.mean(cH * MH + cT * MT)),
                    share_T=float(np.mean(cT * qT) / np.mean(cH * qH + cT * qT)),
                    nH=float(MH.sum()), nT=float(MT.sum()),
                    truth_H=truth_H, truth_A=truth_A))
        if rep == 0:
            print(f"    first replication in {time.time()-t0:.1f}s")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"rows_cxr_{tag}.csv", index=False)
    print(f"    {len(out):,} rows in {time.time()-t0:.0f}s")
    return out


if __name__ == "__main__":
    base = build("no_history", 3)
    print("SEMI-SYNTHETIC: real structure, prescribed margins")
    for name, (dH, dA) in REGIMES.items():
        run("no_history", 3, df=semisynth(base, dH, dA), tag=f"ss_{name}", reps=200)

    print("\nREAL DATA, corrected allocator")
    for dz in (3, 2):
        run("no_history", dz, reps=200)

    frames = [pd.read_csv(f) for f in sorted(OUT.glob("rows_cxr_*.csv"))]
    r = pd.concat(frames)
    r.to_csv(OUT / "rows_cxr_all.csv", index=False)
    for tag in r.tag.unique():
        x = r[r.tag == tag]
        print("\n" + "=" * 74)
        print(f"{tag}:  truth Delta_H={x.truth_H.iloc[0]:+.4f}  Delta_A={x.truth_A.iloc[0]:+.4f}")
        print("=" * 74)
        print("\nRMSE of the limiting margin (x1000):")
        lim = "err_H" if abs(x.truth_H.iloc[0]) <= abs(x.truth_A.iloc[0]) else "err_A"
        print((x.pivot_table(index="budget_frac", columns="method", values=lim,
                             aggfunc=lambda v: 1000*np.sqrt(np.mean(v**2)))).round(2).to_string())
        print("\nrecovers the full-data conclusion (%):")
        print((x.pivot_table(index="budget_frac", columns="method",
                             values="correct_state") * 100).round(1).to_string())
        print("\nshare of spend on assisted reads:")
        print(x.pivot_table(index="budget_frac", columns="method",
                            values="share_T").round(3).to_string())
