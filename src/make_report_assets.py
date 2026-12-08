"""Builds compact LaTeX tables (booktabs) from results/tables/*.csv and copies
figures into report/ so the report folder compiles stand-alone (e.g. Overleaf)."""
import shutil

import pandas as pd
from scipy.stats import kendalltau, spearmanr

from common import ROOT

T = ROOT / "results" / "tables"
OUT_T = ROOT / "report" / "tables"
OUT_F = ROOT / "report" / "figures"
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)
for f in (ROOT / "results" / "figures").glob("*.pdf"):
    shutil.copy(f, OUT_F / f.name)


def esc(s):
    """Escape a cell value for LaTeX and turn <=, >=, > into math symbols."""
    return (str(s).replace("\\", "/").replace("$", r"\$").replace("{", r"\{").replace("}", r"\}")
            .replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
            .replace("<=", r"$\le$").replace(">=", r"$\ge$").replace(">", r"$>$").replace("#", r"\#"))


# readable column headers for the report (CSV files keep the original names)
HEADER = [("macro_f1_ci95", "Macro-F1 95% CI"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC"),
          ("pr_auc", "PR-AUC"), ("accuracy", "Accuracy"), ("cv_", "CV "), ("val_", "val. "),
          ("train_", "train "), ("_mean", " mean"), ("_std", " sd"), ("_sd", " sd"),
          ("perm:", "perm. "), ("imp:", "imp. "), ("R2", "R²"), ("_", " ")]


def pretty(c):
    """Turn a CSV column name such as cv_macro_f1_mean into 'CV Macro-F1 mean'."""
    for a, b in HEADER:
        c = c.replace(a, b)
    return c.replace("R²", "$R^2$")


def tex(df, name, fmt=None, colfmt=None, size=r"\small", digits=3):
    """Write df as a compact booktabs table to report/tables/<name>.tex."""
    fmt = fmt or {}
    cols = list(df.columns)
    colfmt = colfmt or ("l" + "r" * (len(cols) - 1))
    lines = [size, r"\begin{tabular}{" + colfmt + "}", r"\toprule",
             " & ".join(esc(pretty(c)).replace(r"\$R^2\$", "$R^2$") for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if pd.isna(v) if not isinstance(v, str) else False:
                cells.append("--")
            elif c in fmt:
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append(f"{v:.{digits}f}")
            else:
                cells.append(esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_T / f"{name}.tex").write_text("\n".join(lines) + "\n")


def rd(n):
    """Read results/tables/<n>.csv."""
    return pd.read_csv(T / f"{n}.csv")


# ---------------- Q1
a = rd("q1_audit_table")
a = a[["feature", "type", "missing", "missing_%", "n_unique", "min", "median", "max", "notes"]]
tex(a, "q1_audit", {"missing_%": "{:.2f}", "min": "{:.0f}", "median": "{:.1f}", "max": "{:.0f}"}, "llrrrrrrp{5.4cm}", r"\scriptsize")
tex(rd("q1_dataset_summary"), "q1_summary", colfmt="lr")
tex(rd("q1_split_sizes"), "q1_splits", {"positive_%": "{:.2f}"})
s = rd("q1_stratification")
tex(s, "q1_strat", {"mean_abs_dev_pp": "{:.3f}", "p95_abs_dev_pp": "{:.3f}", "max_abs_dev_pp": "{:.3f}"}, "llrrr")
lk = rd("q1_leakage_demo")
tex(lk, "q1_leakage", {c: "{:.4f}" for c in lk.columns[1:]}, "p{8.2cm}rrrr", r"\scriptsize")

# ---------------- Q2
v = rd("q2_validation_metrics")
v["params"] = v["params"].str.replace("'", "")
tex(v[["model", "params", "accuracy", "macro_f1", "roc_auc", "pr_auc"]], "q2_val",
    colfmt="lp{6.3cm}rrrr", size=r"\scriptsize")
pc = rd("q2_per_class_metrics")
tex(pc, "q2_perclass", {"support": "{:.0f}"})
im = rd("q2_imbalance")
tex(im, "q2_imbalance", colfmt="llrrrrrrr", size=r"\scriptsize")
ex = rd("q2_error_examples")
ex = ex.rename(columns={"education-num": "edu", "marital-status": "marital", "capital-gain": "cap.gain",
                        "capital-loss": "cap.loss", "hours-per-week": "hours", "relationship": "relation"})
tex(ex, "q2_errors", {"p_>50K": "{:.2f}"}, "lrrrllllrrrp{3.6cm}", r"\tiny")
sg = rd("q2_error_segments")
tex(sg, "q2_segments", {c: "{:.3f}" for c in ["positive_rate", "error_rate", "FN_rate_among_pos",
                                              "FP_rate_among_neg"]}, size=r"\scriptsize")
tex(rd("q2_error_tag_counts"), "q2_tags", colfmt="llr")

# ---------------- Q3
q = rd("q3_audit")
tex(q, "q3_audit", {c: "{:.3f}" for c in q.columns[2:]}, size=r"\scriptsize")
tex(rd("q3_high_corr_pairs"), "q3_corr", {"pearson_r": "{:.3f}"}, "llr")
m = rd("q3_validation_metrics")
tex(m[["model", "train_RMSE", "train_R2", "val_MAE", "val_RMSE", "val_R2", "val_MAE_$", "val_RMSE_$"]],
    "q3_val", {"val_MAE_$": "{:,.0f}", "val_RMSE_$": "{:,.0f}"}, size=r"\scriptsize")
tex(rd("q3_coefficients"), "q3_coef", size=r"\scriptsize")
tex(rd("q3_correlated_coef_bootstrap"), "q3_boot", size=r"\scriptsize")
tex(rd("q3_large_residuals").drop(columns=["row_id"]), "q3_resid", {c: "{:.2f}" for c in
    ["MedInc", "AveRooms", "AveBedrms", "AveOccup", "actual", "predicted", "residual"]}, size=r"\scriptsize")
tex(rd("q3_residual_segments"), "q3_resseg", {"n": "{:.0f}"})
tex(rd("q3_test_metrics").assign(R2=lambda d: d.R2.round(3) + 0.0), "q3_test")  # +0.0 avoids -0.000
# validation vs. test for the frozen regression models (both fitted on the training part only)
qt = m[["model", "val_RMSE", "val_R2"]].merge(rd("q3_test_metrics")[["model", "RMSE", "R2"]], on="model")
qt = qt.rename(columns={"RMSE": "test_RMSE", "R2": "test_R2"})
qt["delta_RMSE"] = qt["test_RMSE"] - qt["val_RMSE"]
qt[["val_R2", "test_R2"]] = qt[["val_R2", "test_R2"]].round(3) + 0.0  # avoid printing -0.000
tex(qt[["model", "val_RMSE", "test_RMSE", "delta_RMSE", "val_R2", "test_R2"]], "q3_valtest",
    {"delta_RMSE": "{:+.3f}"})

# ---------------- Q4
c = rd("q4_comparison")
c["params"] = c["params"].str.replace("'", "")
c = c.rename(columns={"inference_time_s(3000 rows)": "infer_s", "train_time_s": "train_s"})
tex(c, "q4_comp", {"train_s": "{:.3f}", "infer_s": "{:.3f}"}, "lp{5.6cm}rrrrr", r"\scriptsize")
tex(rd("q4_dt_criterion"), "q4_crit")
tex(rd("q4_rf_tree_correlation"), "q4_rfcorr")
tex(rd("q4_boosting_staged"), "q4_staged", {"learning_rate": "{}", "best_stage": "{:.0f}"})
tex(rd("q4_extra_boosting_summary"), "q4_extra", {"learning_rate": "{}", "n_estimators": "{:.0f}"}, "lrrrrl")
tex(rd("q2_threshold_summary"), "q2_thr", {"value": "{:.2f}"}, "llrrrr")
tex(rd("q3_poly_clipped"), "q3_clip", colfmt="lrrrrl", size=r"\scriptsize")
tex(rd("q5_subjective_sensitivity"), "q5_subj", colfmt="p{3.4cm}p{3.6cm}lrlrrr", size=r"\scriptsize")
fi = rd("q4_feature_importance")
pv = fi.pivot_table(index="feature", columns="model", values=["impurity_importance", "perm_importance_mean"])
pv.columns = [f"{'imp' if a.startswith('imp') else 'perm'}:{b}" for a, b in pv.columns]
pv = pv[[c for c in pv.columns if "RandomForest" in c or "GradientBoosting" in c or "DecisionTree" in c]]
pv = pv.sort_values("perm:RandomForest", ascending=False).reset_index()
tex(pv, "q4_fi", {c: "{:.3f}" for c in pv.columns[1:]}, size=r"\scriptsize")
# rank agreement between impurity and permutation importance (computed from the saved Q4 table)
rk = []
for mdl, d in fi.groupby("model"):
    top_imp = d.nlargest(5, "impurity_importance").feature.tolist()
    top_perm = d.nlargest(5, "perm_importance_mean").feature.tolist()
    rk.append({"model": mdl, "spearman": spearmanr(d.impurity_importance, d.perm_importance_mean).statistic,
               "kendall": kendalltau(d.impurity_importance, d.perm_importance_mean).statistic,
               "top5_overlap": len(set(top_imp) & set(top_perm)),
               "only_in_impurity_top5": ", ".join(f for f in top_imp if f not in top_perm) or "--",
               "only_in_permutation_top5": ", ".join(f for f in top_perm if f not in top_imp) or "--"})
rk = pd.DataFrame(rk)
rk.to_csv(T / "q4_importance_rank_agreement.csv", index=False)
tex(rk, "q4_rank", {"top5_overlap": "{:.0f}"}, colfmt="lrrrll")

# ---------------- Q5
cvd = rd("q5_cv_scores")
tex(cvd, "q5_cv", {"cv_macro_f1_mean": "{:.4f}", "cv_macro_f1_std": "{:.4f}"}, size=r"\scriptsize")
rb = rd("q5_robustness")
tex(rb, "q5_rob", {c: "{:.3f}" for c in rb.columns[2:]} | {"severity": "{}"}, size=r"\scriptsize")
bt = rd("q5_paired_bootstrap")
tex(bt, "q5_boot", {"B": "{:.0f}"}, size=r"\scriptsize", digits=4)
mc = rd("q5_multicriteria")
tex(mc, "q5_mc", {"train_s": "{:.3f}", "infer_s": "{:.3f}"}, size=r"\scriptsize")
tex(rd("q5_criteria_normalised"), "q5_crit", {c: "{:.3f}" for c in
    ["performance", "robustness", "interpretability", "cost", "implementation"]})
tex(rd("q5_sensitivity_oat"), "q5_oat", {"factor": "{}", "margin": "{:.3f}"}, size=r"\scriptsize")
tex(rd("q5_sensitivity_dirichlet"), "q5_dir", colfmt="lr")
tt = rd("q5_test_results")
tex(tt, "q5_test", colfmt="llrrrrrrrl", size=r"\scriptsize")
# validation, 5-fold CV and test Macro-F1 side by side for the seven frozen candidates
vt = mc[["model", "val_macro_f1"]].merge(cvd[["model", "cv_macro_f1_mean", "cv_macro_f1_std"]], on="model")
vt = vt.merge(tt[["model", "macro_f1"]].rename(columns={"macro_f1": "test_macro_f1"}), on="model")
vt["test_minus_val"] = vt["test_macro_f1"] - vt["val_macro_f1"]
vt["test_minus_CV"] = vt["test_macro_f1"] - vt["cv_macro_f1_mean"]
vt["rank_CV"] = vt["cv_macro_f1_mean"].rank(ascending=False).astype(int)
vt["rank_test"] = vt["test_macro_f1"].rank(ascending=False).astype(int)
vt = vt.sort_values("rank_test")
tex(vt, "q5_valtest", {"cv_macro_f1_std": "{:.3f}", "test_minus_val": "{:+.3f}", "test_minus_CV": "{:+.3f}",
                       "rank_CV": "{:.0f}", "rank_test": "{:.0f}"}, size=r"\scriptsize")
cmt = rd("q5_test_confusion")
tex(cmt, "q5_cm", {c: "{:.0f}" for c in ["TN", "FP", "FN", "TP", "predicted_>50K", "actual_>50K"]},
    size=r"\scriptsize")
sgt = rd("q5_test_segments")
sgt.columns = [c.replace("_error_rate", " error").replace("_FN_rate_among_pos", " FN rate")
               .replace("_FP_rate_among_neg", " FP rate").replace("positive_rate", "pos. rate") for c in sgt.columns]
tex(sgt, "q5_seg", {"n": "{:.0f}"}, size=r"\scriptsize")
print("report assets written")
