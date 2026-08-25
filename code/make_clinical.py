"""Table 1 of the results: do deployed human-AI workflows clear both margins?

Six cells from two public reader studies in two specialties.  Each cell is a
matched design in which the same clinician judges the same case with and without
AI, so both potential outcomes are observed and no modelling is involved: the
margins below are sample means over complete data.

  Delta_H = E[Y_T - Y_H]   deployed workflow versus the clinician alone
  Delta_A = E[Y_T - Y_A]   deployed workflow versus the AI alone

Run:  python code/make_clinical.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

Z = 1.6448536269514722          # one-sided 95%, the z_{1-alpha} of the paper

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
GEN = ROOT / "generated"

import collab_cxr as C


def cxr_cell(design, stratum):
    d = C.build(stratum, design)
    return d.Y_H.to_numpy(), d.Y_T.to_numpy(), d.Y_A.to_numpy(), \
        d.experiment_id.to_numpy(), d.patient_id.nunique(), d.experiment_id.nunique()


def derma_cell(phase):
    p1 = pd.read_csv(ROOT / "data/derma/metadata_phase1.csv")
    pk = pd.read_csv(ROOT / f"data/derma/metadata_phase{phase}.csv")
    key = ["participant", "image_id"]
    a = p1.drop_duplicates(subset=key, keep="first")
    b = pk.drop_duplicates(subset=key, keep="first")
    m = a.merge(b, on=key, suffixes=("_1", "_k"))
    m = m[m.AI_prediction_k.notna() & m.prediction_1.notna() & m.prediction_k.notna()]
    gt = m.benign_malignant_1.to_numpy(float)
    return (1 - (m.prediction_1.to_numpy(float) - gt) ** 2,
            1 - (m.prediction_k.to_numpy(float) - gt) ** 2,
            1 - (m.AI_prediction_k.to_numpy(float) - gt) ** 2,
            m.participant.to_numpy(), m.image_id.nunique(), m.participant.nunique())


def cluster_se(x, g):
    n = len(x); dev = x - x.mean()
    tot = pd.Series(dev).groupby(g).sum().to_numpy(); G = len(tot)
    return float(np.sqrt((tot ** 2).sum() * G / max(G - 1, 1)) / n)


CELLS = [
    ("Chest X-ray, design 2, no history",   lambda: cxr_cell(2, "no_history")),
    ("Chest X-ray, design 2, with history", lambda: cxr_cell(2, "with_history")),
    ("Chest X-ray, design 3, no history",   lambda: cxr_cell(3, "no_history")),
    ("Chest X-ray, design 3, with history", lambda: cxr_cell(3, "with_history")),
    ("Melanoma, AI support",                lambda: derma_cell(2)),
    ("Melanoma, AI with explanations",      lambda: derma_cell(3)),
]

rows, macros = [], {}
print(f"{'cell':40s} {'n':>6s} {'clin':>5s} {'Delta_H':>18s} {'Delta_A':>18s}  verdict")
for i, (label, fn) in enumerate(CELLS):
    YH, YT, YA, g, ncase, nclin = fn()
    dH, dA = YT - YH, YT - YA
    mH, mA = float(dH.mean()), float(dA.mean())
    sH, sA = cluster_se(dH, g), cluster_se(dA, g)
    LH, LA = mH - Z * sH, mA - Z * sA        # one-sided level-alpha bounds
    both = (LH > 0) and (LA > 0)              # the paper's rule, not sign of the mean
    rows.append(dict(label=label, n=len(YH), nclin=nclin, ncase=ncase,
                     dH=mH, seH=sH, dA=mA, seA=sA, LH=LH, LA=LA, beats_both=both))
    print(f"{label:40s} {len(YH):6,} {nclin:5d} "
          f"{mH:+.4f} ({sH:.4f}) z={mH/sH:+5.1f} "
          f"{mA:+.4f} ({sA:.4f}) z={mA/sA:+5.1f}  "
          f"{'beats both' if both else 'DOES NOT beat both'}")

t = pd.DataFrame(rows)
t.to_csv(OUT / "clinical_evidence.csv", index=False)
macros["RClinCells"] = str(len(t))
macros["RClinPosHuman"] = str(int((t.dH > 0).sum()))        # positive point estimate
macros["RClinClearsHuman"] = str(int((t.LH > 0).sum()))     # lower bound clears
macros["RClinLosesAgent"] = str(int((t.LA <= 0).sum()))     # fails the agent margin
macros["RClinBeatsBoth"] = str(int(t.beats_both.sum()))
assert int(t.beats_both.sum()) == 0, "a clinical cell now beats both; update the prose"
macros["RClinReads"] = f"{int(t.n.sum()):,}"
macros["RClinClin"] = str(int(t.nclin.sum()))
# Report the range across each group's cells, not one hand-picked row: the
# sentence in Section 5.1 says "every cell", so a single cell cannot stand in
# for it.  Chest X-ray is rows 0-3, melanoma rows 4-5.
def _span(col, lo_first=True):
    v = sorted(col, key=abs)
    return f"{v[0]:+.3f} to {v[-1]:+.3f}"

cxr, derma = t.iloc[:4], t.iloc[4:]
macros["RCxrDH"] = _span(cxr.dH)
macros["RCxrDA"] = _span(cxr.dA)
macros["RDermaDH"] = _span(derma.dH)
macros["RDermaDA"] = _span(derma.dA)

tex = [r"\begin{table}[!ht]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
       r"\caption{Matched human--AI reader studies judged against \emph{both} baselines. "
       r"Each row is one configuration of a reader study, in which a clinician judges the same case with and "
       r"without AI, so both potential outcomes are observed. Outcomes are "
       r"Brier rewards against the reference diagnosis; reader-clustered standard "
       r"errors in parentheses. \textbf{Bold} marks a one-sided 95\% lower bound "
       r"above zero. " + (
           "No cell clears both margins.}" if int(t.beats_both.sum()) == 0
           else f"{int(t.beats_both.sum())} of {len(t)} cells clear both margins."
                "}"), r"\label{tab:clinical}",
       r"\begin{tabular}{lrcc c}", r"\toprule",
       r"Study & Reads & $\Delta_H$ (vs.\ clinician) & $\Delta_A$ (vs.\ AI) & Beats both \\",
       r"\midrule"]
for _, r in t.iterrows():
    dH = f"{r.dH:+.4f} ({r.seH:.4f})"
    if r.LH > 0:
        dH = r"\textbf{" + dH + "}"
    tex.append(f"{r.label} & {int(r.n):,} & {dH} & "
               f"{r.dA:+.4f} ({r.seA:.4f}) & {'yes' if r.beats_both else 'no'} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(GEN / "table_clinical.tex").write_text("\n".join(tex) + "\n")

lines = ["% Generated by code/make_clinical.py -- do not edit by hand."]
for k in sorted(macros):
    lines.append(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{macros[k]}}}")
(GEN / "clinical_macros.tex").write_text("\n".join(lines) + "\n")
print("\nwrote table_clinical.tex and clinical_macros.tex")
for k in sorted(macros):
    print(f"  \\{k:18s} = {macros[k]}")
