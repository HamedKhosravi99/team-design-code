"""Build results_macros.tex and every results table from the saved rows.

Implements Appendix C.9: primary metric, Monte Carlo standard errors on every
probability, Wilson intervals under the boundary null, endpoint bias and
one-sided coverage, replay counts, realised cost, allocation shares, and the
gap to the oracle.  No number is typed by hand anywhere.

Run:  python code/make_results.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "generated"
RES = ROOT / "results"
Z = norm.ppf(0.975)

# primary Gaussian cell: the most imbalanced pair, where Proposition 3 bites
GAUSS_PRIMARY = (0.02, 0.10)


def load(tag):
    return pd.read_csv(RES / f"rows_{tag}.csv")


def rate(df, method):
    d = df[df.method == method].decision
    p, n = float(d.mean()), len(d)
    return p, float(np.sqrt(p * (1 - p) / n)), n


def wilson(p, n, z=Z):
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def pct(x):
    return f"{100*x:.1f}"


macros: dict[str, str] = {}
lines: list[str] = []


def note(s=""):
    lines.append(s)
    print(s)


# ---------------------------------------------------------------------------
note("=" * 78)
note("PRIMARY: two-margin decision rate  (percent of replications, +- MCSE)")
note("=" * 78)

PRIMARY = [
    ("bottleneck", "One harder comparison", ["TEAM-Design", "Neyman", "Uniform", "Oracle"],
     dict(TEAM="RBotTeam", Neyman="RBotNeyman", Uniform="RBotUniform", Oracle="RBotOracle")),
    ("balanced", "Balanced comparisons", ["TEAM-Design", "Neyman", "Uniform", "Oracle"],
     dict(TEAM="RBalTeam", Neyman="RBalNeyman", Uniform="RBalUniform", Oracle="RBalOracle")),
    ("cost5", "Unequal cost 5:1", ["TEAM-Design", "Neyman", "EqualCost", "Oracle"],
     dict(TEAM="RCostTeam", Neyman="RCostNeyman", EqualCost="RCostEqual", Oracle="RCostOracle")),
    ("null", "Boundary null", ["TEAM-Design", "Neyman", "Uniform", "Oracle"],
     dict(TEAM="RNullTeam", Neyman="RNullNeyman", Uniform="RNullUniform", Oracle="RNullOracle")),
    ("null_reversed", "Boundary null, reversed pilot",
     ["TEAM-Design", "Neyman", "Uniform", "Oracle"],
     dict(TEAM="RNullRevTeam", Neyman="RNullRevNeyman", Uniform="RNullRevUniform")),
]

summary_rows = []
for tag, label, methods, macro_map in PRIMARY:
    df = load(tag)
    note(f"\n{label}   (R = {len(df[df.method == methods[0]])})")
    for m in methods:
        p, se, n = rate(df, m)
        lo, hi = wilson(p, n)
        note(f"   {m:12s} {100*p:5.1f}%   MCSE {100*se:4.2f}   Wilson95 [{100*lo:4.1f}, {100*hi:4.1f}]")
        key = {"TEAM-Design": "TEAM", "Neyman": "Neyman", "Uniform": "Uniform",
               "EqualCost": "EqualCost", "Oracle": "Oracle"}.get(m)
        if key in macro_map:
            macros[macro_map[key]] = pct(p)
        summary_rows.append(dict(setting=label, method=m, rate=p, mcse=se, n=n))

# ---------------------------------------------------------------------------
note("\n" + "=" * 78)
note("GAUSSIAN ACQUISITION  (Appendix C.10)")
note("=" * 78)
g = load("gaussian")
gp = g[(g.true_dH == GAUSS_PRIMARY[0]) & (g.true_dA == GAUSS_PRIMARY[1])]
note(f"\nPrimary cell (Delta_H, Delta_A) = {GAUSS_PRIMARY}   R = {len(gp[gp.method=='team'])}")
for m in ("team", "eig", "decision-wellspec", "decision-diffuse", "decision-misspec",
          "equal", "oracle"):
    d = gp[gp.method == m]
    p, se = float(d.decision.mean()), float(np.sqrt(d.decision.mean()*(1-d.decision.mean())/len(d)))
    note(f"   {m:19s} {100*p:5.1f}%   MCSE {100*se:4.2f}   share to harder endpoint {d.share_hard_endpoint.mean():.3f}")
macros["RBayesTeam"] = pct(gp[gp.method == "team"].decision.mean())
macros["RBayesEIG"] = pct(gp[gp.method == "eig"].decision.mean())
macros["RBayesDecision"] = pct(gp[gp.method == "decision-diffuse"].decision.mean())
macros["RBayesEqual"] = pct(gp[gp.method == "equal"].decision.mean())
macros["RBayesOracle"] = pct(gp[gp.method == "oracle"].decision.mean())
for m, k in (("team", "SShareTeam"), ("eig", "SShareEIG"),
             ("decision-diffuse", "SShareDecision"), ("oracle", "SShareOracle")):
    macros[k] = f"{gp[gp.method == m].share_hard_endpoint.mean():.2f}"

note("\nFull grid, decision rate (%):")
piv = (g.pivot_table(index=["true_dH", "true_dA"], columns="method",
                     values="decision", aggfunc="mean") * 100).round(1)
note(piv.to_string())
note("\nFull grid, share of measurements to the harder endpoint:")
piv2 = g.pivot_table(index=["true_dH", "true_dA"], columns="method",
                     values="share_hard_endpoint", aggfunc="mean").round(3)
note(piv2.to_string())

note("\nNull cells: false-claim rate (%) against the nominal 5%")
gn = pd.read_csv(RES / "rows_gaussian_null.csv")
fc = (gn.pivot_table(index=["true_dH", "true_dA"], columns="method",
                     values="decision") * 100).round(2)
note(fc.to_string())
macros["RGaussNullTwoStage"] = f'{100*gn[(gn.true_dH==0.0)&(gn.true_dA==0.10)&(gn.method=="team")].decision.mean():.1f}'
macros["RGaussNullAdaptive"] = f'{100*gn[(gn.true_dH==0.0)&(gn.true_dA==0.10)&(gn.method=="decision-diffuse")].decision.mean():.1f}'

note("\nNull (0,0): bias of the reported endpoint estimate (SE of a mean is ~0.0105)")
z = gn[(gn.true_dH == 0.0) & (gn.true_dA == 0.0)]
for m in sorted(z.method.unique()):
    d = z[z.method == m]
    bH, bA = d.est_H.mean(), d.est_A.mean()
    se = float(np.sqrt(d.est_H.var(ddof=1) / len(d)))
    note(f"   {m:19s} bias_H {bH:+.5f}  bias_A {bA:+.5f}  (MCSE {se:.5f})"
         f"   nH {d.nH.mean():7.0f}  nA {d.nA.mean():7.0f}")

note("\nPilot-fraction sweep, cell (0.02, 0.10): decision rate (%)")
pf = pd.read_csv(RES / "rows_gaussian_pilot.csv")
note((pf.pivot_table(index="pilot_frac", columns="method", values="decision") * 100).round(1).to_string())

bs = pd.read_csv(RES / "rows_gaussian_budget.csv")
note("\nBudget sweep (decision rate %), cell (0.02, 0.10):")
b1 = bs[(bs.true_dH == 0.02) & (bs.true_dA == 0.10)]
note((b1.pivot_table(index="n_total", columns="method", values="decision") * 100).round(1).to_string())
note("\nBudget sweep, balanced cell (0.02, 0.02):")
b2 = bs[(bs.true_dH == 0.02) & (bs.true_dA == 0.02)]
note((b2.pivot_table(index="n_total", columns="method", values="decision") * 100).round(1).to_string())

pw = pd.read_csv(RES / "rows_gaussian_power.csv")
note("\nTotal measurements required to reach power 0.70 / 0.80:")
note(pw.pivot_table(index=["true_dH", "true_dA"], columns="method",
                    values=["n_for_070", "n_for_080"]).to_string())

# ---------------------------------------------------------------------------
note("\n" + "=" * 78)
note("SECONDARY METRICS (Appendix C.9)")
note("=" * 78)
for tag, label in [("bottleneck", "One harder comparison"), ("cost5", "Unequal cost 5:1")]:
    df = load(tag)
    note(f"\n{label}")
    note("   method        bias_H    bias_A     SE_H     SE_A   nrep_H  nrep_A   cost  share_hard")
    for m in df.method.unique():
        d = df[df.method == m]
        note(f"   {m:12s} {d.delta_H.mean()-d.true_dH.iloc[0]:+.4f}  "
             f"{d.delta_A.mean()-d.true_dA.iloc[0]:+.4f}  {d.se_H.mean():.5f}  {d.se_A.mean():.5f}  "
             f"{d.nreplay_H.mean():7.1f} {d.nreplay_A.mean():7.1f}  {d.realized_cost.mean():.3f}  "
             f"{d.share_hard_endpoint.mean():.3f}")

note("\nBoundary null: endpoint bias and one-sided 95% coverage")
for tag in ("null", "null_reversed"):
    df = load(tag)
    note(f"\n  {tag}")
    for m in df.method.unique():
        d = df[df.method == m]
        covH = float((d.lcb_H <= d.true_dH).mean())
        covA = float((d.lcb_A <= d.true_dA).mean())
        note(f"   {m:12s} bias_H {d.delta_H.mean()-d.true_dH.iloc[0]:+.4f}  "
             f"bias_A {d.delta_A.mean()-d.true_dA.iloc[0]:+.4f}  "
             f"cov_H {covH:.3f}  cov_A {covA:.3f}")

# ---------------------------------------------------------------------------
note("\n" + "=" * 78)
note("SENSITIVITY")
note("=" * 78)
note("\nCost ratio (decision rate %):")
rows = []
for ratio in (2, 5, 10):
    df = load(f"cost{ratio}")
    r = {"c_H/c_A": ratio}
    for m in df.method.unique():
        r[m] = float(f"{100 * df[df.method == m].decision.mean():.1f}")
    rows.append(r)
note(pd.DataFrame(rows).to_string(index=False))

note("\nOutcome correlation rho (decision rate %):")
rows = []
for rho in (0, 25, 50, 75):
    for scen in ("bottleneck", "balanced", "null"):
        tag = scen if rho == 0 else f"rho{rho}_{scen}"
        df = load(tag)
        r = {"rho": rho / 100, "scenario": scen}
        for m in ("TEAM-Design", "Neyman", "Uniform", "Oracle"):
            r[m] = float(f"{100 * df[df.method == m].decision.mean():.1f}")
        rows.append(r)
note(pd.DataFrame(rows).to_string(index=False))

note("\nBalanced regime: paired TEAM - Neyman against pilot size (R=10000)")
for npil in (250, 500, 1000, 2000, 4000):
    d = load(f"balpil{npil}")
    x = d[d.method == "TEAM-Design"].sort_values("rep").decision.values
    y = d[d.method == "Neyman"].sort_values("rep").decision.values
    dif = x - y
    se = float(dif.std(ddof=1) / np.sqrt(len(dif)))
    note(f"   n_pilot={npil:5d}  {100*dif.mean():+6.2f} pts  (paired MCSE {100*se:.2f}, "
         f"z = {dif.mean()/se:5.1f})")
    macros[f"RBalPil{['','A','B','C','D','E'][[250,500,1000,2000,4000].index(npil)+1]}"] = \
        f"{abs(100*dif.mean()):.1f}"

note("\nPilot and evaluation size (decision rate %):")
rows = []
for tag, lab in [("npilot250", "n_pilot=250"), ("npilot500", "n_pilot=500"),
                 ("npilot1000", "n_pilot=1000"), ("neval1000", "n_eval=1000"),
                 ("neval3000", "n_eval=3000"), ("neval10000", "n_eval=10000")]:
    df = load(tag)
    r = {"setting": lab}
    for m in ("TEAM-Design", "Neyman", "Uniform", "Oracle"):
        r[m] = float(f"{100 * df[df.method == m].decision.mean():.1f}")
    rows.append(r)
note(pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------------------
# results_macros.tex
# ---------------------------------------------------------------------------
_Rprim = len(load("bottleneck")[load("bottleneck").method == "Neyman"])
_Rgalt = len(gp[gp.method == "team"])
_Rgnul = len(gnull[gnull.method == "team"]) if False else None

# ---- Table 1: primary replay experiments --------------------------------
tbl = [r"\begin{table}[!ht]", r"\centering", r"\small",
       r"\setlength{\tabcolsep}{4.5pt}",
       r"\caption{Beats-both decision rate: replications (\%) with both lower bounds "
       r"above zero; under the boundary null this is a false-claim rate at a nominal 5\%. "
       "Monte Carlo errors in parentheses, $R=" + f"{_Rprim:,}".replace(",", "{,}") +
       r"$ per row. The uniform column is an equal cost split in the unequal-cost row. "
       r"The oracle allocates from the true gains, a reference design and not a deployable rule.}",
       r"\label{tab:results}", r"\begin{tabular}{lcccc}", r"\toprule",
       r"Setting & \TEAM & Neyman & Uniform & Surrogate oracle \\", r"\midrule"]
NAMES = {"bottleneck": "One harder comparison", "balanced": "Balanced comparisons",
         "cost5": "Unequal replay cost (5:1)", "null": "Boundary null",
         "null_reversed": "Boundary null, reversed pilot"}
for tag, label, methods, _ in PRIMARY:
    df = load(tag)
    if tag == "null":
        tbl.append(r"\midrule")
    cells = []
    for m in ("TEAM-Design", "Neyman", "Uniform" if "Uniform" in methods else "EqualCost",
              "Oracle"):
        pr, se, _ = rate(df, m)
        cells.append(f"{100*pr:.1f} ({100*se:.2f})")
    tbl.append(f"{NAMES[tag]} & " + " & ".join(cells) + r" \\")
tbl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(GEN / "table_results.tex").write_text("\n".join(tbl) + "\n")

gzero = gn[(gn.true_dH == 0.0) & (gn.true_dA == 0.0)]

# ---- Table 2: matched-validity comparison --------------------------------
fair = pd.read_csv(RES / "rows_fair.csv")
FKEY = {"team": "Team", "bayes-batch": "Batch", "decision-diffuse": "Seq",
        "eig": "EIG", "equal": "Equal", "oracle": "Oracle",
        "anytime-valid": "Anytime"}
for _, r in fair.iterrows():
    k = FKEY[r.method]
    macros[f"RFair{k}Pow"] = f"{100*r.raw_power:.1f}"
    macros[f"RFair{k}Size"] = f"{100*r.raw_size:.1f}"
    macros[f"RFair{k}Corr"] = f"{100*r.size_corrected:.1f}"
    macros[f"SFair{k}"] = f"{r.share:.2f}"
_t = fair[fair.method == "team"].iloc[0]
_s = fair[fair.method == "decision-diffuse"].iloc[0]
macros["RFairGapRaw"] = f"{100*(_s.raw_power - _t.raw_power):.1f}"
macros["RFairGapCorr"] = f"{100*(_s.size_corrected - _t.size_corrected):.1f}"
macros["RFairGapShare"] = f"{100*(1 - (_s.size_corrected-_t.size_corrected)/(_s.raw_power-_t.raw_power)):.0f}"

FROWS = [("team", r"\TEAM"), ("bayes-batch", "Bayesian decision-targeted, batch"),
         ("eig", "Parameter-EIG"), ("equal", "Equal split"),
         ("oracle", "Surrogate oracle")]
g2 = [r"\begin{table}[!ht]", r"\centering", r"\small",
      r"\setlength{\tabcolsep}{4.5pt}",
      r"\caption{Gaussian acquisition at $(\Delta_H,\Delta_A)=(0.02,0.10)$ with a "
      r"shared pilot charged to a common budget. Every method spends the same total. "
      r"\emph{False claim} is measured at the least-favorable null $\Delta_H=0$. "
      r"\emph{Size-corrected power} calibrates each critical value so all methods "
      r"have exactly 5\% false-claim rate; it needs the null distribution, so it "
      r"upper-bounds any implementable correction. Every rule commits to an "
      r"allocation before measuring, so every fixed-sample bound is exact. "
      f"$R={int(_t.R_null):,}$ at the null and $R={int(_t.R_alt):,}$ at the alternative." + "}",
      r"\label{tab:gaussian}", r"\begin{tabular}{lcccc}", r"\toprule",
      r"Method & Power & False claim & Size-corrected & Share to harder \\",
      r"\midrule"]
for m, lab in FROWS:
    r = fair[fair.method == m].iloc[0]
    if m == "oracle":
        g2.append(r"\midrule")
    sh = f"{r.share:.2f}"
    g2.append(f"{lab} & {100*r.raw_power:.1f} & {100*r.raw_size:.1f} & "
              f"{100*r.size_corrected:.1f} & {sh}" + r" \\")
g2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(GEN / "table_gaussian.tex").write_text("\n".join(g2) + "\n")

# ---- stabiliser sweep and the surrogate gap ------------------------------
tau = pd.read_csv(RES / "rows_tau.csv")
_b = tau.loc[tau.size_corrected.idxmax()]
macros["RTauBest"] = f"{_b.tau:g}"
macros["RTauBestPow"] = f"{100*_b.size_corrected:.1f}"
macros["RTauLoPow"] = f"{100*tau.iloc[0].size_corrected:.1f}"
macros["RTauLo"] = f"{tau.iloc[0].tau:g}"
macros["RTauHiPow"] = f"{100*tau.iloc[-1].size_corrected:.1f}"
macros["RTauHi"] = f"{tau.iloc[-1].tau:g}"
note("\nStabiliser sweep (TEAM-Design):")
note(tau.assign(**{c: (100*tau[c]).round(1) for c in
                   ("raw_power", "raw_size", "size_corrected")}).to_string(index=False))

sur = pd.read_csv(RES / "rows_surrogate.csv").iloc[0]
for k, v in (("SurrOptSplit", sur.split_power_optimal), ("SurrMmxSplit", sur.split_minimax),
             ("SurrStabSplit", sur.split_stabilised)):
    macros["R" + k] = f"{v:.3f}"
for k, v in (("SurrOptPow", sur.power_at_optimal), ("SurrMmxPow", sur.power_at_minimax),
             ("SurrStabPow", sur.power_at_stabilised)):
    macros["R" + k] = f"{100*v:.1f}"
macros["RSurrLoss"] = f"{100*(sur.power_at_optimal - sur.power_at_minimax):.1f}"
note(f"\nSurrogate gap: optimal {sur.split_power_optimal:.3f} -> {100*sur.power_at_optimal:.1f}%, "
     f"minimax {sur.split_minimax:.3f} -> {100*sur.power_at_minimax:.1f}%, "
     f"stabilised {sur.split_stabilised:.3f} -> {100*sur.power_at_stabilised:.1f}%")

macros["RBiasAdaptive"] = f'{1000*float(pd.concat([gzero[gzero.method=="decision-diffuse"].est_H, gzero[gzero.method=="decision-diffuse"].est_A]).mean()):.1f}'
macros["RBiasTwoStage"] = f'{1000*float(pd.concat([gzero[gzero.method=="team"].est_H, gzero[gzero.method=="team"].est_A]).mean()):.1f}'

# ---- mechanism macros: allocation share, endpoint SEs, realised cost -----
for tag, key in (("bottleneck", "Bot"), ("balanced", "Bal"), ("cost5", "Cost")):
    df = load(tag)
    for m, mk in (("TEAM-Design", "Team"), ("Neyman", "Neyman"), ("Uniform", "Uniform"),
                  ("EqualCost", "Equal"), ("Oracle", "Oracle")):
        d = df[df.method == m]
        if not len(d):
            continue
        macros[f"Share{key}{mk}"] = f"{d.share_hard_endpoint.mean():.2f}"
        macros[f"SEH{key}{mk}"] = f"{d.se_H.mean():.4f}"
        macros[f"SEA{key}{mk}"] = f"{d.se_A.mean():.4f}"
        macros[f"Cost{key}{mk}"] = f"{d.realized_cost.mean():.3f}"
        macros[f"NreplayH{key}{mk}"] = f"{d.nreplay_H.mean():.0f}"
        macros[f"NreplayA{key}{mk}"] = f"{d.nreplay_A.mean():.0f}"

# ---- budget regime crossover in the Gaussian design ----------------------
_bs = pd.read_csv(RES / "rows_gaussian_budget.csv")
_c = _bs[(_bs.true_dH == 0.02) & (_bs.true_dA == 0.10)]
_piv = _c.pivot_table(index="n_total", columns="method", values="decision")
_ahead = _piv.index[(_piv["team"] >= _piv["eig"]).values]
macros["RXoverN"] = f"{int(_ahead.min()):,}" if len(_ahead) else "n/a"
for _n, _k in ((8000, "Lo"), (20000, "Hi")):
    macros[f"RXover{_k}Team"] = f"{100*_piv.loc[_n, 'team']:.1f}"
    macros[f"RXover{_k}EIG"] = f"{100*_piv.loc[_n, 'eig']:.1f}"
note(f"\nGaussian: TEAM first matches EIG at n_total = {macros['RXoverN']}")

# ---- null coverage envelope and worst endpoint bias ----------------------
_cov, _bias = [], []
for _t in ("null", "null_reversed"):
    _d = load(_t)
    for _m in _d.method.unique():
        _x = _d[_d.method == _m]
        _cov += [float((_x.lcb_H <= _x.true_dH).mean()), float((_x.lcb_A <= _x.true_dA).mean())]
        _bias += [abs(_x.delta_H.mean() - _x.true_dH.iloc[0]),
                  abs(_x.delta_A.mean() - _x.true_dA.iloc[0])]
macros["RCovLo"] = f"{min(_cov):.3f}"
macros["RCovHi"] = f"{max(_cov):.3f}"
macros["RMaxBiasNull"] = f"{max(_bias):.4f}"
note(f"\nNull coverage envelope {min(_cov):.3f}-{max(_cov):.3f}, max |bias| {max(_bias):.5f}")

# ---- cost-adjusted outcome and minimum meaningful margin -----------------
_cr, _cn = load("costed_raw"), load("costed_net")
_db = load("delta_bot")
macros["RCostedRaw"] = pct(_cr[_cr.method == "TEAM-Design"].decision.mean())
_nrate = _cn[_cn.method == "TEAM-Design"].decision
macros["RCostedNet"] = pct(_nrate.mean())
macros["RCostedNetHits"] = f"{int(_nrate.sum()):,}"
macros["RCostedReps"] = f"{len(_nrate):,}"
macros["RPrice"] = f'{_cn.price.iloc[0]:g}'
macros["RCostedRawH"] = f"{_cr.true_dH.iloc[0]:+.2f}"
macros["RCostedRawA"] = f"{_cr.true_dA.iloc[0]:+.2f}"
macros["RCostedNetH"] = f"{_cn.true_dH.iloc[0]:+.2f}"
macros["RCostedNetA"] = f"{_cn.true_dA.iloc[0]:+.2f}"
macros["RDeltaMin"] = f'{_db.delta_H.iloc[0]:g}'
for _m, _k in (("TEAM-Design", "Team"), ("Neyman", "Neyman"),
               ("Uniform", "Uniform"), ("Oracle", "Oracle")):
    macros["RDeltaBot" + _k] = pct(_db[_db.method == _m].decision.mean())
note("\n" + "=" * 78)
note("COST-ADJUSTED OUTCOME AND MINIMUM MEANINGFUL MARGIN")
note("=" * 78)
note(f"  raw success  margins ({_cr.true_dH.iloc[0]:+.2f}, {_cr.true_dA.iloc[0]:+.2f}) -> "
     f"TEAM claims beats-both in {100*_cr[_cr.method=='TEAM-Design'].decision.mean():.1f}% of runs")
note(f"  net of time  margins ({_cn.true_dH.iloc[0]:+.2f}, {_cn.true_dA.iloc[0]:+.2f}) at "
     f"price {_cn.price.iloc[0]:g}/hour -> {int(_nrate.sum())} of {len(_nrate):,} runs")
note(f"  minimum meaningful margin delta = {_db.delta_H.iloc[0]:g}:")
for _m in ("TEAM-Design", "Neyman", "Uniform", "Oracle"):
    note(f"     {_m:12s} {100*_db[_db.method==_m].decision.mean():5.1f}%")

# ---- paired contrasts: methods share pilots and outcomes within a replication
note("\n" + "=" * 78)
note("PAIRED CONTRASTS (same pilot and outcomes within a replication)")
note("=" * 78)
CONTRASTS = [("bottleneck", "TEAM-Design", "Neyman", "GainBot"),
             ("delta_bot", "TEAM-Design", "Neyman", "GainDelta"),
             ("balanced", "TEAM-Design", "Neyman", "GapBal"),
             ("cost5", "TEAM-Design", "Neyman", "GainCost"),
             ("cost5", "TEAM-Design", "Oracle", "GapCostOracle")]
for tag, a, b, key in CONTRASTS:
    d = load(tag)
    x = d[d.method == a].sort_values("rep").decision.values
    y = d[d.method == b].sort_values("rep").decision.values
    dif = x - y
    se = float(dif.std(ddof=1) / np.sqrt(len(dif)))
    note(f"  {tag:11s} {a} - {b}: {100*dif.mean():+6.2f} pts  "
         f"paired MCSE {100*se:.2f}  z = {dif.mean()/se:.1f}")
    macros["R" + key] = f"{abs(100*dif.mean()):.1f}"
    macros["R" + key + "Z"] = f"{abs(dif.mean()/se):.1f}"


# Measurements to reach the pre-specified power targets, on the pre-specified
# grid.  Reported for TEAM-Design against parameter-EIG only: both commit to an
# allocation before measuring, so the comparison is at matched validity.  The
# decision-targeted rule sizes itself from the data and its raw counts are not
# comparable, which is what the fair comparison exists to correct.
def _npow(dH, dA, method, target="n_for_070"):
    row = pw[(pw.true_dH == dH) & (pw.true_dA == dA) & (pw.method == method)]
    return f"{int(row[target].iloc[0]):,}"

macros["RPowBalTeam"] = _npow(0.02, 0.02, "team")
macros["RPowBalEIG"] = _npow(0.02, 0.02, "eig")
macros["RPowGapTeam"] = _npow(0.02, 0.10, "team")
macros["RPowGapEIG"] = _npow(0.02, 0.10, "eig")
# The pre-registration in Appendix B.5 promises both targets, so both are read.
macros["RPowBalTeamB"] = _npow(0.02, 0.02, "team", "n_for_080")
macros["RPowBalEIGB"] = _npow(0.02, 0.02, "eig", "n_for_080")
macros["RPowGapTeamB"] = _npow(0.02, 0.10, "team", "n_for_080")
macros["RPowGapEIGB"] = _npow(0.02, 0.10, "eig", "n_for_080")
# The grid's two intermediate cells, so the Takeaway accounts for all four.
macros["RPowEasyTeamB"] = _npow(0.05, 0.10, "team", "n_for_080")
macros["RPowEasyEIGB"] = _npow(0.05, 0.10, "eig", "n_for_080")

# The three decision-targeted priors, averaged over the four pre-registered
# grid cells.  Appendix B.5 typed these as literals, which a reseed could
# leave stale; the average is over cells, not replications, so each cell
# counts once whatever its size.
_gz = pd.read_csv(RES / "rows_gaussian.csv")
def _prior(method):
    cells = _gz[_gz.method == method].groupby(["true_dH", "true_dA"]).decision.mean()
    return f"{100 * cells.mean():.1f}"

macros["RPriorWell"] = _prior("decision-wellspec")
macros["RPriorDiffuse"] = _prior("decision-diffuse")
macros["RPriorMisspec"] = _prior("decision-misspec")

tex = ["% Generated by code/make_results.py -- do not edit by hand.",
       "% Every empirical number in the manuscript reads a macro from this file."]
for k in sorted(macros):
    tex.append(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{macros[k]}}}")
(GEN / "results_macros.tex").write_text("\n".join(tex) + "\n")

# ---- Table 3 (appendix): every sensitivity sweep -------------------------
def _row(tag, label, cols=("TEAM-Design", "Neyman", "Uniform", "Oracle")):
    d = load(tag)
    out = []
    for m in cols:
        if m in set(d.method):
            pr, se, _ = rate(d, m)
            out.append(f"{100*pr:.1f} ({100*se:.2f})")
        else:
            out.append("--")
    return f"{label} & " + " & ".join(out) + r" \\"

t3 = [r"\begin{table}[!ht]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
      r"\caption{Sensitivity sweeps. Beats-both decision rate with Monte Carlo "
      r"standard errors in parentheses. The uniform column is an equal cost split "
      r"in the unequal-cost rows. Cost-ratio rows use 20{,}000 replications and the "
      r"5:1 row repeats Table~\ref{tab:results}, while the correlation and size "
      r"sweeps use 2{,}000. The $n_{\mathrm{pilot}}=500$ and $n_{\mathrm{eval}}=3{,}000$ rows "
      r"are the primary setting run once in each sweep.}",
      r"\label{tab:sensitivity}", r"\begin{tabular}{lcccc}", r"\toprule",
      r"Setting & \TEAM & Neyman & Uniform & Surrogate oracle \\", r"\midrule",
      r"\multicolumn{5}{l}{\emph{Replay cost ratio $c_H/c_A$}} \\"]
for _r in (2, 5, 10):
    t3.append(_row(f"cost{_r}", f"\\quad {_r}:1",
                   ("TEAM-Design", "Neyman", "EqualCost", "Oracle")))
t3.append(r"\midrule")
t3.append(r"\multicolumn{5}{l}{\emph{Outcome correlation $\rho$ (Gaussian copula)}} \\")
for _rho in (25, 50, 75):
    for _sc, _nm in (("bottleneck", "bottleneck"), ("balanced", "balanced")):
        t3.append(_row(f"rho{_rho}_{_sc}", f"\\quad $\\rho={_rho/100:.2f}$, {_nm}"))
t3.append(r"\midrule")
t3.append(r"\multicolumn{5}{l}{\emph{Pilot and evaluation size, one-bottleneck regime}} \\")
for _n in (250, 500, 1000):
    t3.append(_row(f"npilot{_n}", f"\\quad $n_{{\\mathrm{{pilot}}}}={_n}$"))
for _n in (1000, 3000, 10000):
    t3.append(_row(f"neval{_n}", f"\\quad $n_{{\\mathrm{{eval}}}}={_n:,}$"))
t3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(GEN / "table_sensitivity.tex").write_text("\n".join(t3) + "\n")

pd.DataFrame(summary_rows).to_csv(RES / "summary_primary.csv", index=False)
(ROOT / "results" / "results_log.txt").write_text("\n".join(lines) + "\n")

note("\n" + "=" * 78)
note(f"wrote results_macros.tex ({len(macros)} macros), table_results.tex, results_log.txt")
note("=" * 78)
for k in sorted(macros):
    note(f"  \\{k:20s} = {macros[k]}")
