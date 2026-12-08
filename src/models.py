"""Model factories shared by Questions 2, 4 and 5 (classification task).

Every factory returns a full sklearn Pipeline (preprocessing + estimator), so
that fitting it on any training subset is leakage-safe.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, OrdinalEncoder, StandardScaler)
from sklearn.tree import DecisionTreeClassifier

from common import CAT_COLS, NUM_COLS, SEED, make_preprocessor

SKEWED = ["capital-gain", "capital-loss", "fnlwgt"]


def _log1p_pre(scale=True):
    """Variant representation: log1p on skewed monetary features before scaling."""
    other = [c for c in NUM_COLS if c not in SKEWED]
    steps_log = [("impute", SimpleImputer(strategy="median")),
                 ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    steps_num = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps_log.append(("scale", StandardScaler()))
        steps_num.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("log", Pipeline(steps_log), SKEWED),
        ("num", Pipeline(steps_num), other),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=10, sparse_output=False))]),
         CAT_COLS)])


def _categorical_pre(n_bins):
    """Representation for CategoricalNB: quantile-binned numerics + ordinal cats.
    Bin edges and category vocabularies are learned on training data only."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                                   strategy="quantile",
                                                   quantile_method="averaged_inverted_cdf"))]),
         NUM_COLS),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                 unknown_value=-1, min_frequency=10)),
                          ("shift", FunctionTransformer(lambda a: a + 1))]),
         CAT_COLS)])


def build(name: str, params: dict | None = None) -> Pipeline:
    """Return the full Pipeline (preprocessing + estimator) for a model name and parameter dict."""
    p = dict(params or {})
    if name == "Dummy":
        return Pipeline([("pre", make_preprocessor()),
                         ("clf", DummyClassifier(strategy="most_frequent"))])
    if name == "LogReg":
        rep = p.pop("representation", "standard")
        pre = _log1p_pre() if rep == "log1p" else make_preprocessor()
        return Pipeline([("pre", pre), ("clf", LogisticRegression(
            max_iter=5000, random_state=SEED, **p))])
    if name == "GaussianNB":
        rep = p.pop("representation", "standard")
        pre = _log1p_pre() if rep == "log1p" else make_preprocessor()
        return Pipeline([("pre", pre), ("clf", GaussianNB(**p))])
    if name == "CategoricalNB":
        n_bins = p.pop("n_bins", 10)
        return Pipeline([("pre", _categorical_pre(n_bins)),
                         # min_categories=60 >= the largest number of codes any column can have
                         # (up to 30 bins; at most 43 levels incl. "Missing"/unknown for categoricals),
                         # so a category or bin that is unseen in training still has a smoothed probability
                         ("clf", CategoricalNB(min_categories=60, **p))])
    if name == "kNN":
        rep = p.pop("representation", "standard")
        pre = _log1p_pre() if rep == "log1p" else make_preprocessor()
        return Pipeline([("pre", pre), ("clf", KNeighborsClassifier(n_jobs=-1, **p))])
    # tree models: scaling is irrelevant, one-hot needed for sklearn trees
    if name == "DecisionTree":
        return Pipeline([("pre", make_preprocessor(scale=False)),
                         ("clf", DecisionTreeClassifier(random_state=SEED, **p))])
    if name == "RandomForest":
        return Pipeline([("pre", make_preprocessor(scale=False)),
                         ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1, **p))])
    if name == "AdaBoost":
        depth = p.pop("base_depth", 1)
        return Pipeline([("pre", make_preprocessor(scale=False)),
                         ("clf", AdaBoostClassifier(
                             estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                             random_state=SEED, **p))])
    if name == "GradientBoosting":
        return Pipeline([("pre", make_preprocessor(scale=False)),
                         ("clf", GradientBoostingClassifier(random_state=SEED, **p))])
    raise ValueError(name)


def oversample(X, y, seed=SEED):
    """Random oversampling of the minority class - applied to TRAINING rows only."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(minority, len(majority) - len(minority), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    return X.iloc[idx].reset_index(drop=True), y[idx]
