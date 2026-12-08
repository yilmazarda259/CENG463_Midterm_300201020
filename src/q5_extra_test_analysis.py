"""Question 5(e) - extra reporting on the single test evaluation.

Refits the selected model (Logistic Regression) and the strongest alternative
(Gradient Boosting) on train+validation with the FROZEN hyper-parameters from
q5_frozen_protocol.json, exactly as q5_selection.py does, and reports
  - the confusion matrices on the test partition, and
  - error rates on the test partition by input segment (the Q2 segments plus sex).
Nothing here is used to choose or change a model, threshold or weight: this only
describes the test predictions that q5_selection.py already scored.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from common import TAB_DIR, load_json, save_table, split_adult
from models import build

X_train, X_val, X_test, y_train, y_val, y_test = split_adult()
X_dev = pd.concat([X_train, X_val])
y_dev = pd.concat([y_train, y_val])
protocol = load_json("q5_frozen_protocol")
selected = protocol["selected_model"]
MODELS = [selected, "GradientBoosting"]

pred = {}
for name in MODELS:
    m = build(name, protocol["candidates"][name]).fit(X_dev, y_dev)
    pred[name] = m.predict(X_test)
yt = y_test.values

# the predictions must be the ones scored in q5_test_results
scored = pd.read_csv(TAB_DIR / "q5_test_results.csv").set_index("model")
for name in MODELS:
    assert np.isclose(f1_score(yt, pred[name], average="macro"), scored.loc[name, "macro_f1"])

# confusion matrices (rows = true class, positive class = >50K)
cm_rows = []
for name in MODELS:
    tn, fp, fn, tp = confusion_matrix(yt, pred[name], labels=[0, 1]).ravel()
    cm_rows.append({"model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                    "predicted_>50K": tp + fp, "actual_>50K": tp + fn,
                    "missed_share_of_>50K": fn / (tp + fn), "false_alarm_share_of_<=50K": fp / (tn + fp)})
cm_df = pd.DataFrame(cm_rows)
save_table(cm_df, "q5_test_confusion")
print(cm_df.to_string())

# error rates by segment on the test partition (same definitions as Q2, plus sex)
seg = pd.DataFrame({
    "married_civ_spouse": X_test["marital-status"] == "Married-civ-spouse",
    "capital_gain>0": X_test["capital-gain"] > 0,
    "education>=Bachelors(13)": X_test["education-num"] >= 13,
    "hours>=45": X_test["hours-per-week"] >= 45,
    "occupation_missing": X_test["occupation"].isna(),
    "age<30": X_test["age"] < 30,
    "sex_female": X_test["sex"] == "Female",
}).values
seg_names = ["married_civ_spouse", "capital_gain>0", "education>=Bachelors(13)", "hours>=45",
             "occupation_missing", "age<30", "sex_female"]
rows = []
for j, c in enumerate(seg_names):
    for flag in [True, False]:
        mask = seg[:, j] == flag
        t = yt[mask]
        row = {"segment": c, "value": flag, "n": int(mask.sum()), "positive_rate": t.mean()}
        for name in MODELS:
            p = pred[name][mask]
            short = "LR" if name == "LogReg" else "GB"
            row[f"{short}_error_rate"] = (p != t).mean()
            row[f"{short}_FN_rate_among_pos"] = ((p == 0) & (t == 1)).sum() / max((t == 1).sum(), 1)
            row[f"{short}_FP_rate_among_neg"] = ((p == 1) & (t == 0)).sum() / max((t == 0).sum(), 1)
        rows.append(row)
seg_df = pd.DataFrame(rows)
save_table(seg_df, "q5_test_segments", float_fmt="%.3f")
print(seg_df.to_string())
