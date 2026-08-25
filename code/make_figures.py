"""Build one figure per Results subsection, so each sits beside its own claim.

  fig_alloc.pdf      Section 5.2  where the budget goes, by scenario
  fig_semisynth.pdf  Section 5.3  error on the limiting margin against budget,
                                  on real chest X-ray structure
  fig_scope.pdf      Section 5.4  the two scope conditions: the balanced-regime
                                  penalty and its decay, and where tau belongs

Run:  python code/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter  # noqa: E402

from team_design import gaussian_pilot_se  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

INK = "#1a1a1a"
TEAL = "#0f6e6e"        # TEAM-Design
GREY = "#8c8c8c"        # Neyman
LGREY = "#c4c4c4"       # uniform / equal split
GOLD = "#b8860b"        # oracle
PLUM = "#7d5ba6"        # AI-uncertainty
SAND = "#b07d4f"        # constant-q


def style():
    mpl.rcParams.update({
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.facecolor": "white", "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 7.2, "axes.labelsize": 7.2, "axes.titlesize": 7.6,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
        "axes.edgecolor": INK, "axes.linewidth": 0.7,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def load(tag):
    return pd.read_csv(RES / f"rows_{tag}.csv")


def share(df, m):
    """Share of realised budget spent on the smaller-margin comparison."""
    d = df[df.method == m].share_hard_endpoint
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=400)
    plt.close(fig)
    print(f"  wrote {FIG / (name + '.pdf')}")


style()

# ---- Section 5.2: where the budget goes ------------------------------------
SCEN = [("bottleneck", "One bottleneck"), ("balanced", "Balanced"),
        ("cost5", "Cost 5:1")]
SERIES = [("TEAM-Design", "TEAM-Design", TEAL), ("Neyman", "Neyman", GREY),
          (None, "Uniform / equal", LGREY), ("Oracle", "Surrogate oracle", GOLD)]

fig, ax = plt.subplots(figsize=(3.2, 1.45))
w, x = 0.20, np.arange(len(SCEN))
for k, (m, lab, col) in enumerate(SERIES):
    vals, errs = [], []
    for tag, _ in SCEN:
        df = load(tag)
        mm = m or ("EqualCost" if "EqualCost" in set(df.method) else "Uniform")
        v, e = share(df, mm)
        vals.append(v)
        errs.append(e)
    ax.bar(x + (k - 1.5) * w, vals, w, yerr=errs, color=col, label=lab,
           error_kw=dict(lw=0.7, capsize=1.6, ecolor=INK), zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([s[1] for s in SCEN])
ax.axhline(0.5, lw=0.8, ls=(0, (3, 2)), color=INK, zorder=4)
ax.annotate("equal split", xy=(2.42, 0.55), fontsize=6.2, color=INK, ha="right")
ax.set_ylabel("budget share to\nlimiting comparison", labelpad=2)
ax.set_ylim(0, 1.05)
ax.grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17),
          handlelength=0.9, columnspacing=0.8, handletextpad=0.4)
save(fig, "fig_alloc")

# ---- Section 5.3: real chest X-ray structure -------------------------------
SS = [("team", "TEAM-Design", TEAL, "o", 1.6),
      ("neyman", "Neyman", GREY, "s", 1.1),
      ("uniform", "Uniform", LGREY, "^", 1.1),
      ("ai-uncertainty", "AI-uncertainty", PLUM, "D", 1.1),
      ("constant-q", "Constant $q$", SAND, "v", 1.1)]

d = pd.read_csv(RES / "rows_cxr_ss_agent_hard.csv")
fig, ax = plt.subplots(figsize=(3.2, 1.45))
for key, lab, col, mk, lw in SS:
    g = d[d.method == key].groupby("budget_frac").err_A
    rmse = 1000 * np.sqrt(g.apply(lambda x: (x ** 2).mean()))
    ax.plot(rmse.index, rmse.values, marker=mk, ms=2.8, lw=lw, color=col,
            label=lab, zorder=3 if key == "team" else 2)
ax.set_xlabel("budget fraction")
ax.set_ylabel(r"RMSE ($10^{-3}$)")
ax.grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)
ax.legend(loc="upper right", handlelength=1.3, labelspacing=0.25,
          borderpad=0.2, handletextpad=0.4)
save(fig, "fig_semisynth")

# ---- Section 5.4: both scope conditions, one figure beside its own text ----
fig, ax = plt.subplots(1, 2, figsize=(5.8, 1.20))

pil, gap, se = [], [], []
for n in (250, 500, 1000, 2000, 4000):
    dd = load(f"balpil{n}")
    a_ = dd[dd.method == "TEAM-Design"].sort_values("rep").decision.values
    b_ = dd[dd.method == "Neyman"].sort_values("rep").decision.values
    dif = a_ - b_
    pil.append(n)
    gap.append(100 * dif.mean())
    se.append(100 * dif.std(ddof=1) / np.sqrt(len(dif)))
ax[0].axhline(0, lw=0.7, color=INK, zorder=2)
ax[0].errorbar(pil, gap, yerr=np.array(se) * 1.96, marker="o", ms=2.8, lw=1.1,
               color=TEAL, capsize=1.8, elinewidth=0.6, zorder=3)
ax[0].set_xscale("log")
ax[0].xaxis.set_minor_locator(NullLocator())
ax[0].xaxis.set_major_locator(FixedLocator(pil))
ax[0].xaxis.set_major_formatter(ScalarFormatter())
ax[0].set_xticklabels([str(n) for n in pil])
ax[0].set_xlabel("pilot size (tasks)")
ax[0].set_ylabel("TEAM $-$ Neyman (pts)", labelpad=2)
ax[0].set_title("(a) balanced regime", loc="left")
ax[0].grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)

t_ = pd.read_csv(RES / "rows_tau.csv")
ax[1].plot(t_.tau, 100 * t_.size_corrected, marker="o", ms=2.8, lw=1.1,
           color=TEAL, zorder=3)
PILOT_SE = gaussian_pilot_se()          # 1/sqrt(1000); Appendix C.13
ax[1].axvline(PILOT_SE, lw=0.8, ls=(0, (3, 2)), color=GOLD, zorder=2)
ax[1].annotate("pilot SE", xy=(PILOT_SE, 100 * t_.size_corrected.min() + 1.5),
               xytext=(2, 0), textcoords="offset points", color=GOLD, fontsize=6.2)
ax[1].set_xscale("log")
ax[1].xaxis.set_minor_locator(NullLocator())
ax[1].xaxis.set_major_locator(FixedLocator([0.0025, 0.01, 0.03, 0.1]))
ax[1].xaxis.set_major_formatter(ScalarFormatter())
ax[1].set_xticklabels(["0.0025", "0.01", "0.03", "0.1"])
ax[1].set_xlabel(r"stabilizer $\tau$")
ax[1].set_ylabel("size-corrected power (%)", labelpad=2)
ax[1].set_title(r"(b) where $\tau$ belongs", loc="left")
ax[1].grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)

fig.tight_layout(pad=0.25, w_pad=1.4)
save(fig, "fig_scope")

best = t_.loc[t_.size_corrected.idxmax()]
print(f"  pilot sweep: {list(zip(pil, [round(g, 2) for g in gap]))}")
print(f"  tau optimum at {best.tau:g} -> {100 * best.size_corrected:.1f}%")
