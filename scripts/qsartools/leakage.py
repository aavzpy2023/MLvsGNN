"""What an information leak buys, measured in the units the paper reports.

A benchmark can be made to look better by letting the test rows influence something that is supposed to be decided
without them. Three places where that happens, each the honest and the leaky version of one decision:

- preprocessing: the imputer and the scaler are fitted on every row, test rows included, instead of on the training
  rows of the fold;
- feature selection: the importance of each feature is measured on the rows the model is then scored on, instead of
  out of fold inside the training rows;
- model choice: the candidate kept is the one that scores best on the test rows, instead of the one that scores best
  in an inner cross-validation of the training rows.

Two further mechanisms are not protocol but input, so they are not switches here: leaving duplicate records in the
table, and letting rows a model cannot tell apart fall on both sides of a split. The caller prices those by passing a
different table or different splits (qsartools.standardize and qsartools.splits build both versions).

`fold_scores` evaluates one learner over given splits with any subset of the three switches on, so a ladder is a
sequence of calls that turn them off one at a time. Nothing here is specific to a target or a representation: the
same call prices the same mechanism on any data set.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold

from qsartools.feature_selection import (oof_permutation_importance, permutation_importance_mean,
                                         select_by_importance)

MECHANISMS = ("preprocess_before_split", "select_on_test", "tune_on_test")
# Which component each mechanism needs, so that asking for a leak that cannot happen is an error and not a measured
# effect of zero
_REQUIRES = {"preprocess_before_split": "preprocessor", "select_on_test": "select_features",
             "tune_on_test": "candidates"}


def _check_mechanisms(mechanisms, preprocessor, select_features, candidates):
    unknown = sorted(set(mechanisms) - set(MECHANISMS))
    if unknown:
        raise ValueError(f"Unknown mechanism(s) {unknown}; expected a subset of {list(MECHANISMS)}")
    have = {"preprocessor": preprocessor is not None, "select_features": bool(select_features),
            "candidates": bool(candidates)}
    for mechanism in mechanisms:
        if not have[_REQUIRES[mechanism]]:
            raise ValueError(f"mechanism '{mechanism}' needs {_REQUIRES[mechanism]}: without it the leak cannot "
                             f"happen and the measurement would be an effect of zero")


def _inner_cv_score(estimator, X, y, folds, seed):
    scores = []
    for train, test in KFold(n_splits=folds, shuffle=True, random_state=seed).split(X):
        fitted = clone(estimator).fit(X[train], y[train])
        scores.append(r2_score(y[test], fitted.predict(X[test])))
    return float(np.mean(scores))


def fold_scores(estimator, X, y, splits, mechanisms=(), preprocessor=None, select_features=False, candidates=None,
                eval_mask=None, inner_folds=5, importance_repeats=5, seed=42, n_jobs=1):
    """Accuracy of one learner on every split, with the named leakage mechanisms in force. Returns a DataFrame with
    one row per split (Fold, Model, R2, MAE, N_features, N_train, N_test).

    Within a fold the order is: preprocessing, then the choice of model, then feature selection with the model
    chosen, then the refit on the training rows and the score on the test rows. Every mechanism left out of
    `mechanisms` is done the honest way, so a run with `mechanisms=()` is the reference the ladder descends to.

    Args:
        estimator: the learner, cloned before every fit. Used for the importances too, as the project's own
            selection does.
        X: feature matrix, (n_samples, n_features).
        y: target values, one per row of X.
        splits: iterable of (train_idx, test_idx) position arrays, e.g. from qsartools.splits.outer_splits.
        mechanisms: subset of MECHANISMS to switch on. Each one needs its component (a preprocessor,
            select_features, candidates) or the call raises, so that an impossible leak is never reported as a
            mechanism that cost nothing.
        preprocessor: transformer applied before fitting, cloned per fold; fitted on the training rows, or on every
            row when "preprocess_before_split" is on. None applies no preprocessing.
        select_features: True keeps only the features whose permutation importance is positive, measured out of fold
            inside the training rows, or on the test rows when "select_on_test" is on.
        candidates: mapping name -> estimator to choose from, by inner cross-validation of the training rows, or by
            the score on the test rows when "tune_on_test" is on. None or empty uses `estimator` itself.
        eval_mask: optional boolean array over the rows of X. The model is trained on all the training rows of the
            fold, as the protocol under test prescribes, but scored only on the test rows the mask keeps. Two runs on
            tables of different length are comparable this way: both are scored on the rows they share, so the
            difference between them is the mechanism and not a different evaluation set. None scores every test row.
        inner_folds: folds of the inner cross-validation that chooses among `candidates`, and of the out-of-fold
            importances.
        importance_repeats: permutations per feature when measuring importance.
        seed: seed of the inner partitions and of the permutations.
        n_jobs: processes used by the importance computation.
    """
    _check_mechanisms(mechanisms, preprocessor, select_features, candidates)
    X, y = np.asarray(X), np.asarray(y)
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask, dtype=bool)
        if len(eval_mask) != len(y):
            raise ValueError(f"eval_mask has {len(eval_mask)} entries for {len(y)} rows")
    leaks = set(mechanisms)
    rows = []

    for fold, (train, test) in enumerate(splits):
        X_fold = X
        if preprocessor is not None:
            transformer = clone(preprocessor)
            # The leak: the imputer and the scaler see the test rows before the model is fitted
            transformer.fit(X if "preprocess_before_split" in leaks else X[train],
                            y if "preprocess_before_split" in leaks else y[train])
            X_fold = transformer.transform(X)
        X_tr, X_te, y_tr, y_te = X_fold[train], X_fold[test], y[train], y[test]

        name, model = "estimator", estimator
        if candidates:
            if "tune_on_test" in leaks:
                # The leak: every candidate is tried on the rows the winner will be scored on
                scored = {k: r2_score(y_te, clone(c).fit(X_tr, y_tr).predict(X_te)) for k, c in candidates.items()}
            else:
                scored = {k: _inner_cv_score(c, X_tr, y_tr, inner_folds, seed) for k, c in candidates.items()}
            name = max(scored, key=lambda k: scored[k])
            model = candidates[name]

        columns = np.arange(X_fold.shape[1])
        if select_features:
            if "select_on_test" in leaks:
                # The leak: importance is measured on the test rows, and the selected features are scored on them
                importances = permutation_importance_mean(model, X_tr, y_tr, X_te, y_te,
                                                          n_repeats=importance_repeats, seed=seed, n_jobs=n_jobs)
            else:
                importances = oof_permutation_importance(model, X_tr, y_tr, n_folds=inner_folds,
                                                         n_repeats=importance_repeats, seed=seed, n_jobs=n_jobs)
            keep = select_by_importance(importances)
            # A mask that keeps nothing would make the fit meaningless; fall back to every feature and say so
            columns = np.flatnonzero(keep) if keep.any() else columns

        fitted = clone(model).fit(X_tr[:, columns], y_tr)
        pred = fitted.predict(X_te[:, columns])
        scored = np.ones(len(test), dtype=bool) if eval_mask is None else eval_mask[test]
        if not scored.any():
            raise ValueError(f"eval_mask keeps no test row of fold {fold}: there is nothing to score it on")
        rows.append({"Fold": fold, "Model": name, "R2": r2_score(y_te[scored], pred[scored]),
                     "MAE": mean_absolute_error(y_te[scored], pred[scored]), "N_features": len(columns),
                     "N_train": len(train), "N_test": int(scored.sum())})

    return pd.DataFrame(rows)


def ladder(estimator, X, y, splits, rungs, **kwargs):
    """Several `fold_scores` runs under one call, one per rung of a ladder. Returns the concatenation of their
    per-fold tables with a Rung column, so that the price of a mechanism is the difference between two rungs.

    Args:
        estimator: as in `fold_scores`.
        X: as in `fold_scores`.
        y: as in `fold_scores`.
        splits: as in `fold_scores`. Consumed once per rung, so a generator is materialized first.
        rungs: mapping rung name -> the subset of MECHANISMS in force on that rung, in the order to report.
        kwargs: passed through to `fold_scores` (preprocessor, select_features, candidates, inner_folds,
            importance_repeats, seed, n_jobs).
    """
    splits = list(splits)
    tables = []
    for name, mechanisms in rungs.items():
        tables.append(fold_scores(estimator, X, y, splits, mechanisms=mechanisms, **kwargs).assign(Rung=name))
    return pd.concat(tables, ignore_index=True)[["Rung", "Fold", "Model", "R2", "MAE", "N_features", "N_train",
                                                 "N_test"]]


def paired_splits(key, n_splits, n_repeats, seed):
    """Two split lists that differ only in whether near-copies of the test rows are in the training set.

    Returns (leaky, honest). Both share every test set and every training-set size, so the difference between the two
    runs is the mechanism and nothing else. The distinct keys are partitioned; one row per test key is the test row,
    and its remaining rows are its near-copies. The honest training set drops those near-copies; the leaky one keeps
    them and drops as many unrelated rows instead, so that neither arm is penalised for having less data to learn
    from.

    Args:
        key: label per row. Rows sharing a label are copies as far as the mechanism under test is concerned: the same
            compound for duplicate records, the same feature vector for rows a representation cannot tell apart.
        n_splits: folds per repeat.
        n_repeats: repeats of the partition.
        seed: random_state of the partition and of the draw of unrelated rows to drop.
    """
    key = np.asarray(key)
    order = {}
    for label in key:
        order.setdefault(label, len(order))
    index = np.array([order[label] for label in key])
    members = [np.flatnonzero(index == i) for i in range(len(order))]
    rng = np.random.RandomState(seed)
    leaky, honest = [], []

    for _, test_keys in RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(
            np.zeros(len(order))):
        test_idx = np.array([members[i][0] for i in test_keys])
        near_copies = np.concatenate([members[i][1:] for i in test_keys] + [np.empty(0, dtype=int)]).astype(int)
        pool = np.setdiff1d(np.setdiff1d(np.arange(len(key)), test_idx), near_copies)
        drop = rng.choice(pool, size=len(near_copies), replace=False) if len(near_copies) else np.empty(0, dtype=int)
        leaky.append((np.sort(np.concatenate([np.setdiff1d(pool, drop), near_copies])), np.sort(test_idx)))
        honest.append((np.sort(pool), np.sort(test_idx)))
    return leaky, honest
