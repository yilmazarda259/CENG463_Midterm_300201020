"""Shared utilities for the CENG 463 take-home midterm.

Student: Arda Yilmaz (300201020)

All scripts import the data loading, splitting and preprocessing helpers from
this module so that Questions 1, 2, 4 and 5 use exactly the same dataset,
the same fixed split and the same leakage-safe preprocessing pipeline.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "results" / "models"
for d in (TAB_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})

# ----------------------------------------------------------------------------
# Classification data (Adult / Census Income, UCI via OpenML id 1590)
# ----------------------------------------------------------------------------
TARGET = "class"
POS_LABEL = ">50K"
# Size used for all classification experiments (stratified subsample of the
# 48,842 rows; documented in the report).  Chosen so that k-NN, GridSearch,
# Gradient Boosting and the bootstrap/robustness studies run on a laptop CPU.
N_SUBSAMPLE = 15_000
NUM_COLS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss",
            "hours-per-week"]
CAT_COLS = ["workclass", "marital-status", "occupation", "relationship",
            "race", "sex", "native-country"]
# "education" is not used: it is a 1:1 relabelling of education-num (see Q1 audit)


def load_adult_full() -> pd.DataFrame:
    """Load the full Adult CSV (48,842 rows)."""
    df = pd.read_csv(DATA_DIR / "adult.csv")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip()
    return df


def load_adult_subsample() -> pd.DataFrame:
    """Stratified 15,000-row subsample of Adult (seed 42), used by Q1, Q2, Q4, Q5."""
    df = load_adult_full()
    sub, _ = train_test_split(df, train_size=N_SUBSAMPLE, stratify=df[TARGET],
                              random_state=SEED)
    return sub.reset_index(drop=True)


def split_adult():
    """Fixed 60/20/20 stratified train/validation/test split (seed 42).

    The split is created BEFORE any transformation is fitted.
    Returns X_train, X_val, X_test, y_train, y_val, y_test with y in {0,1}.
    """
    df = load_adult_subsample()
    X = df[NUM_COLS + CAT_COLS]
    y = (df[TARGET] == POS_LABEL).astype(int)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(scale: bool = True, min_frequency: int = 10) -> ColumnTransformer:
    """Leakage-safe preprocessing; it is always placed inside a Pipeline so that
    imputation statistics, scaling parameters and category vocabularies are
    learned from training rows (or the training fold) only."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency,
                                 sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_COLS),
        ("cat", Pipeline(cat_steps), CAT_COLS),
    ])


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------

def save_table(df: pd.DataFrame, name: str, index: bool = False,
               float_fmt: str = "%.4f") -> None:
    """Save a results table as CSV and as a LaTeX tabular."""
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    tex = df.to_latex(index=index, float_format=lambda x: float_fmt % x,
                      escape=True)
    (TAB_DIR / f"{name}.tex").write_text(tex)


def save_fig(fig, name: str) -> None:
    """Save a figure as PNG and PDF in results/figures and close it."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def save_json(obj, name: str) -> None:
    """Save selected parameters / protocol to results/models/<name>.json."""
    (MODEL_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))


def load_json(name: str):
    """Load a JSON file written by save_json."""
    return json.loads((MODEL_DIR / f"{name}.json").read_text())


class Timer:
    """Context manager measuring wall-clock time in seconds (.elapsed)."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0

