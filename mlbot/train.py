"""
train.py
========
Model robustness & hyperparameter tuning.

Key upgrades over the original single 80/20 split:
  * PURGED walk-forward cross-validation (an expanding-window TimeSeriesSplit
    with a purge + embargo gap) so labels that look `horizon` bars into the
    future cannot leak across the train/test boundary.
  * Hyperparameter search (Optuna if installed, else RandomizedSearchCV) that
    optimizes average precision -- i.e. it rewards ranking the *real* winners
    above the losers, directly attacking false positives.
  * class_weight="balanced" to handle buy/no-buy imbalance.
  * The decision threshold is chosen from OUT-OF-FOLD predictions to hit a
    target precision -- never from the test set (the original code took the
    98th percentile of the *test* predictions, a look-ahead leak).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlbot.features import FEATURE_COLS, build_features
from mlbot.labels import triple_barrier_labels

warnings.filterwarnings("ignore", category=UserWarning)

LABEL_HORIZON = 10
STOP_MULT = 1.5
REWARD_RISK = 2.0


# --------------------------------------------------------------------------- #
# Dataset preparation                                                          #
# --------------------------------------------------------------------------- #
def prepare_dataset(raw: pd.DataFrame):
    """raw OHLCV -> (feature_df_with_helpers, X, y) with rows fully resolved."""
    feat = build_features(raw)
    feat["target"] = triple_barrier_labels(
        feat, horizon=LABEL_HORIZON, stop_mult=STOP_MULT, reward_risk=REWARD_RISK
    )
    cols = FEATURE_COLS + ["target"]
    feat_clean = feat.dropna(subset=cols)
    X = feat_clean[FEATURE_COLS].copy()
    y = feat_clean["target"].astype(int).copy()
    return feat, X, y


# --------------------------------------------------------------------------- #
# Purged walk-forward splits                                                    #
# --------------------------------------------------------------------------- #
def purged_walk_forward_splits(
    n: int, n_splits: int = 5, horizon: int = LABEL_HORIZON, embargo: int = 5
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Expanding-window splits. The last `horizon + embargo` indices of each train
    block are dropped so a label that peeks `horizon` bars ahead cannot overlap
    the immediately following test block.
    """
    fold = n // (n_splits + 1)
    if fold == 0:
        raise ValueError("Not enough samples for the requested number of splits.")
    gap = horizon + embargo
    for k in range(1, n_splits + 1):
        train_end = fold * k
        test_start = train_end
        test_end = min(fold * (k + 1), n)
        train_idx = np.arange(0, max(0, train_end - gap))
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        yield train_idx, test_idx


def purged_holdout_split(
    n: int, holdout_frac: float = 0.2, horizon: int = LABEL_HORIZON, embargo: int = 5
) -> tuple[int, int]:
    """``(train_end, holdout_start)`` for the final train/holdout split.

    The same purge the CV folds use: a triple-barrier label looks ``horizon``
    bars ahead, so training must stop ``horizon + embargo`` bars before the
    holdout or its last labels are decided by holdout prices -- and the reported
    "out-of-sample" result is then partly in-sample.
    """
    holdout_start = int(n * (1.0 - holdout_frac))
    return max(0, holdout_start - horizon - embargo), holdout_start


# --------------------------------------------------------------------------- #
# Model factory                                                                 #
# --------------------------------------------------------------------------- #
def make_pipeline(params: dict | None = None) -> Pipeline:
    params = params or {}
    clf = HistGradientBoostingClassifier(
        class_weight="balanced",   # handle buy/no-buy imbalance
        random_state=42,
        early_stopping=False,
        **params,
    )
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


DEFAULT_PARAMS = dict(
    learning_rate=0.05, max_depth=3, max_iter=300,
    l2_regularization=1.0, min_samples_leaf=40,
)


# --------------------------------------------------------------------------- #
# Cross-validated scoring + tuning                                              #
# --------------------------------------------------------------------------- #
def _cv_average_precision(X: pd.DataFrame, y: pd.Series, params: dict,
                          splits) -> float:
    scores = []
    for tr, te in splits:
        if y.iloc[tr].nunique() < 2:
            continue
        pipe = make_pipeline(params)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        proba = pipe.predict_proba(X.iloc[te])[:, 1]
        if y.iloc[te].nunique() < 2:
            continue
        scores.append(average_precision_score(y.iloc[te], proba))
    return float(np.mean(scores)) if scores else 0.0


def tune_hyperparameters(X: pd.DataFrame, y: pd.Series, n_splits: int = 5,
                         n_trials: int = 40, seed: int = 42) -> dict:
    """Returns the best parameter dict, optimizing CV average precision."""
    splits = list(purged_walk_forward_splits(len(X), n_splits=n_splits))

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: "optuna.Trial") -> float:
            params = dict(
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 6),
                max_iter=trial.suggest_int("max_iter", 100, 500, step=50),
                l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 120, step=10),
                max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 63),
            )
            return _cv_average_precision(X, y, params, splits)

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        print(f"[train] Optuna best CV avg-precision: {study.best_value:.4f}")
        return study.best_params

    except ImportError:
        from sklearn.model_selection import ParameterSampler
        from scipy.stats import loguniform, randint

        print("[train] Optuna not found -> RandomizedSearch fallback.")
        space = dict(
            learning_rate=loguniform(0.01, 0.2),
            max_depth=randint(2, 7),
            max_iter=randint(100, 500),
            l2_regularization=loguniform(1e-3, 10.0),
            min_samples_leaf=randint(20, 120),
        )
        best, best_score = DEFAULT_PARAMS, -1.0
        for params in ParameterSampler(space, n_iter=n_trials, random_state=seed):
            score = _cv_average_precision(X, y, dict(params), splits)
            if score > best_score:
                best, best_score = dict(params), score
        print(f"[train] RandomizedSearch best CV avg-precision: {best_score:.4f}")
        return best


# --------------------------------------------------------------------------- #
# Out-of-fold predictions + threshold selection                                #
# --------------------------------------------------------------------------- #
def oof_predictions(X: pd.DataFrame, y: pd.Series, params: dict,
                    n_splits: int = 5) -> pd.Series:
    """Concatenated out-of-fold probabilities (leak-free, for threshold tuning)."""
    oof = pd.Series(np.nan, index=X.index)
    for tr, te in purged_walk_forward_splits(len(X), n_splits=n_splits):
        if y.iloc[tr].nunique() < 2:
            continue
        pipe = make_pipeline(params)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return oof


def select_threshold(y_true: pd.Series, proba: pd.Series,
                     target_precision: float = 0.58,
                     min_trade_frac: float = 0.03) -> float:
    """
    Lowest threshold whose precision on OOF data still meets `target_precision`,
    subject to taking at least `min_trade_frac` of bars as trades. Falls back to
    a high quantile if the precision target is never met.
    """
    mask = proba.notna()
    yt, p = y_true[mask].to_numpy(), proba[mask].to_numpy()
    if len(p) == 0:
        return 0.5
    candidates = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 100)))
    min_trades = max(5, int(min_trade_frac * len(p)))
    best = None
    for thr in sorted(candidates):  # ascending -> first hit = most trades
        sel = p >= thr
        if sel.sum() < min_trades:
            continue
        prec = precision_score(yt, sel, zero_division=0)
        if prec >= target_precision:
            best = thr
            break
    if best is None:
        best = float(np.quantile(p, 0.90))
    return float(best)


# --------------------------------------------------------------------------- #
# High-level trainer                                                            #
# --------------------------------------------------------------------------- #
@dataclass
class TrainedStrategy:
    pipeline: Pipeline
    threshold: float
    params: dict
    feature_cols: list = field(default_factory=lambda: list(FEATURE_COLS))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X[self.feature_cols])[:, 1]


def train_strategy(X: pd.DataFrame, y: pd.Series, n_splits: int = 5,
                   n_trials: int = 40, tune: bool = True) -> TrainedStrategy:
    """Tune -> pick threshold from OOF -> refit pipeline on all training data."""
    params = tune_hyperparameters(X, y, n_splits=n_splits, n_trials=n_trials) \
        if tune else dict(DEFAULT_PARAMS)
    oof = oof_predictions(X, y, params, n_splits=n_splits)
    threshold = select_threshold(y, oof)
    print(f"[train] Selected decision threshold (OOF): {threshold:.4f}")
    pipe = make_pipeline(params)
    pipe.fit(X, y)
    return TrainedStrategy(pipeline=pipe, threshold=threshold, params=params)
