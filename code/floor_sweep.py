"""Probability-floor sweep. q_min is a stated input of the design (Eq. 4 and
Algorithm 1), applied identically to every method, so raising it is a protocol
choice rather than a change to the rule. Question: is there a floor at which
TEAM keeps its precision advantage on the limiting margin AND stops losing the
two-margin decision by starving the easy one?"""
import sys, collab_cxr as C
qmin = float(sys.argv[1])
C.Q_MIN = qmin                      # read as a global inside allocate().scale()
base = C.build("no_history", 3)
df = C.semisynth(base, *C.REGIMES["agent_hard"])
C.run("no_history", 3, df=df, tag=f"floor{int(round(qmin*100)):03d}", reps=200)
