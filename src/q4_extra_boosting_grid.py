"""Question 4(d) - extended learning-rate grid for the two boosting models.

In the main Q4 grid the selected learning rates (AdaBoost 1.0, Gradient
Boosting 0.3) were the largest values tried. This script extends the grids
above those values and scores every configuration on the VALIDATION partition
with the same protocol as Q4. It is a check only: the frozen Q4/Q5 models are
not changed and the test set is not used.
"""
import itertools

import pandas as pd
from sklearn.metrics import f1_score

from common import Timer, load_json, save_table, split_adult
from models import build

X_train, X_val, X_test, y_train, y_val, y_test = split_adult()
del X_test, y_test  # never used here

EXTENDED = {
    "AdaBoost": {"n_estimators": [50, 100, 200, 400], "learning_rate": [1.0, 1.5, 2.0, 3.0],
                 "base_depth": [1, 2]},
    "GradientBoosting": {"n_estimators": [50, 100, 200, 400], "learning_rate": [0.3, 0.5, 0.7, 1.0],
                         "max_depth": [2, 3, 5], "subsample": [1.0]},
}
selected = load_json("q4_best_params")

rows = []
for name, grid in EXTENDED.items():
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid, vals))
        m = build(name, params)
        with Timer() as t:
            m.fit(X_train, y_train)
        rows.append({"model": name, **params,
                     "train_macro_f1": f1_score(y_train, m.predict(X_train), average="macro"),
                     "val_macro_f1": f1_score(y_val, m.predict(X_val), average="macro"),
                     "fit_s": t.elapsed})
grid_df = pd.DataFrame(rows)
save_table(grid_df, "q4_extra_boosting_grid")

# best validation score per learning rate, and the frozen Q4 choice for comparison
summary = (grid_df.sort_values("val_macro_f1", ascending=False)
           .groupby(["model", "learning_rate"], as_index=False).first()
           [["model", "learning_rate", "n_estimators", "val_macro_f1", "train_macro_f1"]])
summary["frozen_Q4_choice"] = [
    "yes" if r.learning_rate == selected[r.model]["learning_rate"]
    and r.n_estimators == selected[r.model]["n_estimators"] else "" for r in summary.itertuples()]
save_table(summary, "q4_extra_boosting_summary")
print(summary.to_string())
