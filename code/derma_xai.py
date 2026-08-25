"""Independent replication: melanoma diagnosis with and without AI support.

Chanda et al. (Nature Communications 2024) ran a three-phase reader study in
which clinicians diagnosed dermoscopic images first without AI (phase 1) and
then with the AI's diagnosis (phase 2).  The same clinician sees the same image
in both phases, which supplies matched potential outcomes:

    Y_H  phase-1 diagnosis     (clinician alone)
    Y_T  phase-2 diagnosis     (clinician with AI)
    Y_A  the AI's diagnosis    (free on every image)

Scored by Brier reward against the ground-truth label, where a clinician may
answer nevus, melanoma, or nevus-but-excise (0, 1, 0.5).

Two things differ from the chest X-ray study, deliberately.  No read time is
recorded, so every purchase costs the same and the budget is a count of reads.
And the only covariate available before buying a read is the AI's own binary
prediction, since the dermoscopic attributes in metadata_gt.csv are expert
ground-truth annotations and would leak the diagnosis.  Thin covariates and unit
costs isolate the bottleneck term from the variance-modelling machinery.

Data: figshare article 23766477.  Run:  python code/derma_xai.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import collab_cxr as C

ROOT = Path(__file__).resolve().parent.parent
DERMA = ROOT / "data" / "derma"
FEATURES = ["ai_pred", "group"]


def build() -> pd.DataFrame:
    """Matched (clinician, image) rows with both potential outcomes."""
    p1 = pd.read_csv(DERMA / "metadata_phase1.csv")
    p2 = pd.read_csv(DERMA / "metadata_phase2.csv")
    # the README warns that the 3rd and 13th image in each group are identical,
    # so a naive join would duplicate those reads
    key = ["participant", "image_id"]
    a = p1.drop_duplicates(subset=key, keep="first")
    b = p2.drop_duplicates(subset=key, keep="first")
    m = a.merge(b, on=key, suffixes=("_1", "_2"))
    m = m[m.AI_prediction_2.notna() & m.prediction_1.notna() & m.prediction_2.notna()]
    gt = m.benign_malignant_1.to_numpy(float)
    out = pd.DataFrame({
        "experiment_id": m.participant.to_numpy(),
        "patient_id": m.image_id.to_numpy(),
        "Y_H": 1.0 - (m.prediction_1.to_numpy(float) - gt) ** 2,
        "Y_T": 1.0 - (m.prediction_2.to_numpy(float) - gt) ** 2,
        "Y_A": 1.0 - (m.AI_prediction_2.to_numpy(float) - gt) ** 2,
        "c_H": 1.0, "c_T": 1.0,                       # no read time recorded
        "ai_pred": m.AI_prediction_2.to_numpy(float),
        "group": m.group_1.to_numpy(float),
    })
    # the AI prediction is binary here, so there is no confidence to rank on and
    # the AI-uncertainty baseline necessarily coincides with uniform
    out["ai_uncertainty"] = 0.5
    return out


if __name__ == "__main__":
    df = build()
    dH = float((df.Y_T - df.Y_H).mean())
    dA = float((df.Y_T - df.Y_A).mean())
    print(f"{len(df):,} matched reads | {df.experiment_id.nunique()} clinicians | "
          f"{df.patient_id.nunique()} images")
    print(f"observed margins: Delta_H={dH:+.4f}  Delta_A={dA:+.4f}\n")

    print("SEMI-SYNTHETIC on the dermatology structure")
    for name, (tH, tA) in C.REGIMES.items():
        C.run("no_history", 0, df=C.semisynth(df, tH, tA), tag=f"dx_{name}",
              reps=200, features=FEATURES)
    print("\nREAL dermatology data")
    C.run("no_history", 0, df=df, tag="dx_real", reps=200, features=FEATURES)

    r = pd.concat([pd.read_csv(f) for f in sorted(C.OUT.glob("rows_cxr_dx_*.csv"))])
    r.to_csv(C.OUT / "rows_derma_all.csv", index=False)
    M = ["team", "neyman", "uniform", "constant-q"]
    for tag in r.tag.unique():
        x = r[r.tag == tag]
        tH, tA = x.truth_H.iloc[0], x.truth_A.iloc[0]
        lim = "err_H" if abs(tH) <= abs(tA) else "err_A"
        print("\n" + "=" * 74)
        print(f"{tag}   dH={tH:+.3f} dA={tA:+.3f}   limiting: {lim[-1]}")
        print("=" * 74)
        piv = (x.pivot_table(index="budget_frac", columns="method", values=lim,
                             aggfunc=lambda v: 1000 * np.sqrt(np.mean(v ** 2))))[M].round(2)
        piv["best"] = piv.idxmin(axis=1)
        print(piv.to_string())
        print("TEAM share to assisted reads:",
              x[x.method == "team"].groupby("budget_frac").share_T.mean().round(3).tolist())
