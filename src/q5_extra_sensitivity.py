"""Question 5(d) - extra sensitivity check for the subjective criteria.

The interpretability and implementation scores (1-5) are judgements, not
measurements. This script reuses the normalised criteria written by
q5_selection.py (no model is refit, the test set is not used) and recomputes
the winner when those two criteria, and then also the hardware-dependent cost
criterion, are removed from the weighting.
"""
import pandas as pd

from common import TAB_DIR, save_table

crit = pd.read_csv(TAB_DIR / "q5_criteria_normalised.csv").set_index("model")
W0 = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15,
      "implementation": 0.10}
scenarios = {
    "default weights": W0,
    "without interpretability and implementation": {k: v for k, v in W0.items()
                                                    if k not in ("interpretability", "implementation")},
    "measured criteria only (performance, robustness)": {"performance": 0.40, "robustness": 0.20},
}
rows = []
for name, w in scenarios.items():
    total = sum(w.values())
    score = sum(crit[c] * v / total for c, v in w.items())  # weights renormalised to sum to 1
    ranked = score.sort_values(ascending=False)
    rows.append({"scenario": name,
                 "weights": ", ".join(f"{c} {v / total:.2f}" for c, v in w.items()),
                 "winner": ranked.index[0], "winner_score": ranked.iloc[0],
                 "runner_up": ranked.index[1], "runner_up_score": ranked.iloc[1],
                 "LogReg_score": score["LogReg"], "GradientBoosting_score": score["GradientBoosting"]})
out = pd.DataFrame(rows)
save_table(out, "q5_subjective_sensitivity")
print(out.to_string())
