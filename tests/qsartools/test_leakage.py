"""qsartools.leakage: every switch must change the one decision it names, and inflate the score when it can."""
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from qsartools.leakage import MECHANISMS, fold_scores, ladder, paired_splits


def noisy_problem(n=120, n_informative=2, n_noise=40, seed=0):
    """A few features carry the signal and many carry none, which is the situation feature selection is used in."""
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, n_informative + n_noise))
    y = X[:, :n_informative].sum(axis=1) + rng.normal(scale=0.5, size=n)
    return X, y


def two_folds(n):
    half = n // 2
    return [(np.arange(half, n), np.arange(half)), (np.arange(half), np.arange(half, n))]


def test_no_mechanism_is_the_honest_reference():
    X, y = noisy_problem()
    scores = fold_scores(LinearRegression(), X, y, two_folds(len(y)))
    assert list(scores.columns) == ["Fold", "Model", "R2", "MAE", "N_features", "N_train", "N_test"]
    assert scores.Fold.tolist() == [0, 1]
    assert (scores.N_features == X.shape[1]).all()
    assert scores.Model.unique().tolist() == ["estimator"]


def test_selecting_on_the_test_rows_inflates_the_score():
    X, y = noisy_problem()
    folds = two_folds(len(y))
    honest = fold_scores(Ridge(), X, y, folds, select_features=True, importance_repeats=3, seed=1)
    leaky = fold_scores(Ridge(), X, y, folds, mechanisms=["select_on_test"], select_features=True,
                        importance_repeats=3, seed=1)
    assert leaky.R2.mean() > honest.R2.mean()


def test_choosing_the_model_on_the_test_rows_inflates_the_score():
    X, y = noisy_problem()
    folds = two_folds(len(y))
    candidates = {"ridge": Ridge(), "tree": DecisionTreeRegressor(random_state=0), "knn": KNeighborsRegressor(3),
                  "constant": DummyRegressor()}
    honest = fold_scores(Ridge(), X, y, folds, candidates=candidates, inner_folds=3, seed=1)
    leaky = fold_scores(Ridge(), X, y, folds, mechanisms=["tune_on_test"], candidates=candidates, inner_folds=3,
                        seed=1)
    assert leaky.R2.mean() >= honest.R2.mean()
    assert set(leaky.Model) <= set(candidates)


def test_the_preprocessing_switch_changes_where_the_transformer_is_fitted():
    """Scaling is fitted on the test rows too, so the transformed matrix, and the score, are not the honest ones."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(80, 3))
    X[:40] *= 50  # the two halves have very different spreads, so fitting on both changes each one's scaling
    y = X[:, 0] / np.abs(X[:, 0]).max() + rng.normal(scale=0.1, size=80)
    folds = two_folds(len(y))
    honest = fold_scores(KNeighborsRegressor(3), X, y, folds, preprocessor=StandardScaler())
    leaky = fold_scores(KNeighborsRegressor(3), X, y, folds, mechanisms=["preprocess_before_split"],
                        preprocessor=StandardScaler())
    assert not np.allclose(honest.R2.to_numpy(), leaky.R2.to_numpy())


def test_a_mechanism_without_its_component_is_an_error_not_a_zero_effect():
    X, y = noisy_problem(n=40, n_noise=3)
    folds = two_folds(len(y))
    for mechanism in MECHANISMS:
        with pytest.raises(ValueError, match="needs"):
            fold_scores(Ridge(), X, y, folds, mechanisms=[mechanism])


def test_an_unknown_mechanism_is_rejected():
    X, y = noisy_problem(n=40, n_noise=3)
    with pytest.raises(ValueError, match="Unknown mechanism"):
        fold_scores(Ridge(), X, y, two_folds(len(y)), mechanisms=["dropout_on_tuesdays"])


def test_selection_keeps_every_feature_when_nothing_looks_important():
    """A mask that kept nothing would make the fit meaningless, so the fold falls back to the full matrix."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(60, 4))
    y = rng.normal(size=60)  # no relation at all
    scores = fold_scores(DummyRegressor(), X, y, two_folds(len(y)), select_features=True, importance_repeats=2)
    assert (scores.N_features == 4).all()


def test_eval_mask_scores_only_the_rows_it_keeps_and_trains_on_all():
    X, y = noisy_problem(n=80, n_noise=4)
    folds = two_folds(len(y))
    mask = np.zeros(len(y), dtype=bool)
    mask[::2] = True
    masked = fold_scores(LinearRegression(), X, y, folds, eval_mask=mask)
    full = fold_scores(LinearRegression(), X, y, folds)
    assert (masked.N_test < full.N_test).all(), "fewer rows are scored"
    assert (masked.N_train == full.N_train).all(), "but the model still trains on every training row"
    assert not np.allclose(masked.R2.to_numpy(), full.R2.to_numpy())


def test_eval_mask_rejects_a_wrong_length_and_an_empty_fold():
    X, y = noisy_problem(n=40, n_noise=3)
    folds = two_folds(len(y))
    with pytest.raises(ValueError, match="entries for"):
        fold_scores(LinearRegression(), X, y, folds, eval_mask=np.ones(7, dtype=bool))
    only_first_half = np.zeros(len(y), dtype=bool)
    only_first_half[: len(y) // 2] = True
    with pytest.raises(ValueError, match="keeps no test row"):
        fold_scores(LinearRegression(), X, y, folds, eval_mask=only_first_half)


def test_ladder_reports_one_block_per_rung_in_order():
    X, y = noisy_problem()
    rungs = {"R0": ["select_on_test"], "R1": []}
    table = ladder(Ridge(), X, y, two_folds(len(y)), rungs, select_features=True, importance_repeats=3, seed=1)
    assert table.Rung.tolist() == ["R0", "R0", "R1", "R1"]
    assert table.columns[0] == "Rung"
    priced = table.groupby("Rung").R2.mean()
    assert priced["R0"] > priced["R1"], "the leaky rung must sit above the honest one"


KEYS = ["a", "a", "b", "b", "b"] + [f"s{i}" for i in range(15)]


def test_paired_splits_differ_only_in_the_near_copies():
    """The whole point of the pair: same test rows, same amount of training data, and the near-copies of the test
    rows present on one side only. Comparing a grouped partition with an ungrouped one instead would compare two
    different partitions, whose fold-to-fold spread is an order above the effect being measured."""
    key = np.array(KEYS)
    leaky, honest = paired_splits(KEYS, n_splits=5, n_repeats=2, seed=0)
    assert len(leaky) == len(honest) == 10
    copies_seen = 0
    for (train_leaky, test), (train_honest, test_honest) in zip(leaky, honest):
        assert np.array_equal(test, test_honest), "both arms must score the same rows"
        assert len(train_leaky) == len(train_honest), "neither arm may train on more data than the other"
        assert not set(train_leaky) & set(test) and not set(train_honest) & set(test)
        assert not [i for i in train_honest if key[i] in key[test]], "the honest arm kept a near-copy"
        copies_seen += len([i for i in train_leaky if key[i] in key[test]])
    assert copies_seen > 0, "the leaky arm must actually contain near-copies"


def test_paired_splits_test_one_row_per_key():
    _, honest = paired_splits(KEYS, n_splits=4, n_repeats=1, seed=0)
    for _, test in honest:
        assert len(set(np.array(KEYS)[test])) == len(test)


def test_paired_splits_without_any_repeated_key_are_identical():
    singles = [f"s{i}" for i in range(12)]
    leaky, honest = paired_splits(singles, n_splits=4, n_repeats=1, seed=3)
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(leaky, honest))


def test_ladder_accepts_a_generator_of_splits():
    X, y = noisy_problem(n=60, n_noise=4)
    table = ladder(Ridge(), X, y, iter(two_folds(len(y))), {"a": [], "b": []})
    assert len(table) == 4
