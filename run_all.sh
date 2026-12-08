#!/usr/bin/env bash
# Reproduces every table and figure in results/ (about 10 min on an Apple M2 CPU; longer on a 2-vCPU Colab runtime).
set -euo pipefail
cd "$(dirname "$0")/src"
PY=${PYTHON:-python}
$PY download_data.py          # skipped automatically if data/*.csv already exist
$PY environment_info.py
$PY q1_data_leakage.py  | tee ../results/q1_log.txt
$PY q2_classification.py | tee ../results/q2_log.txt
$PY q3_regression.py    | tee ../results/q3_log.txt
$PY q4_trees_ensembles.py | tee ../results/q4_log.txt   # needs Q2 outputs
$PY q4_extra_boosting_grid.py | tee ../results/q4_extra_log.txt      # check: larger learning rates
$PY q5_selection.py     | tee ../results/q5_log.txt     # needs Q2 + Q4 outputs
$PY q5_extra_sensitivity.py | tee ../results/q5_extra_log.txt        # reads Q5 tables only
$PY q5_extra_test_analysis.py | tee ../results/q5_extra_test_log.txt # confusion matrix + test segments (frozen models)
$PY make_report_assets.py
