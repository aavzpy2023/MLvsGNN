import numpy as np
import pytest
from sklearn.model_selection import RepeatedKFold, train_test_split

from qsartools.splits import (fingerprint_groups, grouped_repeated_kfold, holdout_split, murcko_scaffolds, outer_splits,
                              random_repeated_kfold, scaffold_repeated_kfold)

# Three benzene derivatives, two pyridines, two naphthalenes, an acyclic molecule and singletons
SMILES = ["c1ccccc1O", "c1ccccc1N", "c1ccccc1C", "c1ccncc1O", "c1ccncc1C", "c1ccc2ccccc2c1O", "c1ccc2ccccc2c1N",
          "CCO", "C1CCCCC1O", "C1CCNCC1", "c1ccoc1", "c1ccsc1C", "O=C1CCCN1", "c1cnc2ccccc2c1"]


def check_partition(splits, n, n_splits):
    for r in range(len(splits) // n_splits):
        tests = [te for _, te in splits[r * n_splits:(r + 1) * n_splits]]
        assert sorted(np.concatenate(tests)) == list(range(n)), "every sample tested once per repeat"
        for tr, te in splits[r * n_splits:(r + 1) * n_splits]:
            assert not set(tr) & set(te) and len(tr) + len(te) == n


def test_murcko_scaffolds():
    sc = murcko_scaffolds(["c1ccccc1O", "c1ccccc1N", "CCO", "not_a_smiles", "C[C@H](N)c1ccccc1"])
    assert sc[0] == sc[1] == "c1ccccc1" and sc[2] == "" and sc[3] == "" and sc[4] == "c1ccccc1"


def test_random_equals_sklearn_and_is_a_partition():
    splits = list(random_repeated_kfold(len(SMILES), n_splits=3, n_repeats=2, seed=1))
    ref = list(RepeatedKFold(n_splits=3, n_repeats=2, random_state=1).split(np.zeros(len(SMILES))))
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(splits, ref))
    check_partition(splits, len(SMILES), 3)


def test_scaffold_split_keeps_scaffolds_together():
    groups = murcko_scaffolds(SMILES)
    splits = list(scaffold_repeated_kfold(SMILES, n_splits=3, n_repeats=3, seed=0))
    check_partition(splits, len(SMILES), 3)
    for tr, te in splits:
        assert not set(groups[tr]) & set(groups[te])


def test_scaffold_split_is_reproducible_and_seed_dependent():
    a = list(scaffold_repeated_kfold(SMILES, 3, 2, seed=0))
    b = list(scaffold_repeated_kfold(SMILES, 3, 2, seed=0))
    c = list(scaffold_repeated_kfold(SMILES, 3, 2, seed=5))
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert any(not np.array_equal(x[1], y[1]) for x, y in zip(a, c))


def test_outer_splits_dispatch():
    assert len(list(outer_splits(SMILES, 3, 2, 0, "random"))) == 6
    assert len(list(outer_splits(SMILES, 3, 2, 0, "scaffold"))) == 6
    with pytest.raises(ValueError, match="Unknown split kind"):
        list(outer_splits(SMILES, kind="cluster"))


def test_holdout_equals_train_test_split():
    tr, te = holdout_split(100, test_size=0.15, seed=42)
    ref_tr, ref_te = train_test_split(np.arange(100), test_size=0.15, random_state=42)
    assert np.array_equal(tr, ref_tr) and np.array_equal(te, ref_te) and len(te) == 15


def test_grouped_kfold_with_one_row_per_group_is_the_row_level_partition():
    grouped = list(grouped_repeated_kfold([f"g{i}" for i in range(len(SMILES))], n_splits=3, n_repeats=2, seed=1))
    rows = list(random_repeated_kfold(len(SMILES), n_splits=3, n_repeats=2, seed=1))
    assert all(np.array_equal(np.sort(a[0]), np.sort(b[0])) and np.array_equal(np.sort(a[1]), np.sort(b[1]))
               for a, b in zip(grouped, rows))


def test_grouped_kfold_never_splits_a_group():
    groups = ["a", "a", "b", "b", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
    splits = list(grouped_repeated_kfold(groups, n_splits=3, n_repeats=3, seed=0))
    check_partition(splits, len(groups), 3)
    for train, test in splits:
        assert not {groups[i] for i in train} & {groups[i] for i in test}


def test_fingerprint_groups_merge_what_the_fingerprint_cannot_resolve():
    enantiomers = ["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1"]
    homologues = ["CCCCCCO", "CCCCCCCO", "CCCCCCCCO"]
    assert len(set(fingerprint_groups(enantiomers))) == 1, "the fingerprint carries no chirality"
    assert len(set(fingerprint_groups(homologues))) == 1, "the fingerprint records occurrence, not chain length"
    assert len(set(fingerprint_groups(enantiomers + homologues))) == 2
    assert len(set(fingerprint_groups(["c1ccccc1O", "c1ccncc1O"]))) == 2, "different rings stay apart"
    assert fingerprint_groups(["not_a_smiles", "not_a_smiles"]).tolist() == ["<unparsable 0>", "<unparsable 1>"]


@pytest.mark.parametrize("together", [["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1"], ["CCCCCCO", "CCCCCCCO"]])
def test_random_outer_splits_keep_one_feature_vector_in_one_fold(together):
    """One input cannot be asked for two answers while one of them sits on the training side."""
    molecules = together + SMILES[:8]
    for train, test in outer_splits(molecules, n_splits=5, n_repeats=1, seed=0):
        assert not ({0, 1} & set(train) and {0, 1} & set(test))


def test_grouped_holdout_keeps_a_group_on_one_side_and_stays_a_partition():
    groups = ["a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"]
    train, test = holdout_split(len(groups), test_size=0.3, seed=0, groups=groups)
    assert sorted(np.concatenate([train, test])) == list(range(len(groups)))
    assert not {groups[i] for i in train} & {groups[i] for i in test}
    assert ({0, 1} <= set(train)) or ({0, 1} <= set(test))


def test_grouped_holdout_with_one_row_per_group_is_the_row_level_split():
    groups = [f"g{i}" for i in range(14)]
    grouped = holdout_split(14, test_size=0.3, seed=0, groups=groups)
    rows = holdout_split(14, test_size=0.3, seed=0)
    assert all(np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(grouped, rows))


def test_grouped_holdout_rejects_a_mismatched_group_count():
    with pytest.raises(ValueError, match="3 labels for 5 samples"):
        holdout_split(5, groups=["a", "b", "c"])


def test_standardized_scaffolds_put_tautomers_of_one_compound_in_one_group():
    """A tautomer moves a double bond in the ring, so the framework as written differs; standardizing restores it."""
    tautomers = ["O=c1cccc[nH]1", "Oc1ccccn1"]
    as_written = murcko_scaffolds(tautomers, standardize=False)
    standardized = murcko_scaffolds(tautomers)
    assert as_written[0] != as_written[1]
    assert standardized[0] == standardized[1]
    for tr, te in scaffold_repeated_kfold(tautomers, n_splits=2, n_repeats=1, seed=0):
        assert len(tr) == 0 or len(te) == 0, "both tautomers must be dealt to the same fold"


def test_generic_scaffold_groups_heteroatom_variants_together():
    from qsartools.splits import murcko_scaffolds
    smiles = ["c1ccccc1CC", "c1ccncc1CC", "C1CCCCC1CC", "CCCC"]
    specific = murcko_scaffolds(smiles)
    generic = murcko_scaffolds(smiles, generic=True)
    assert len(set(specific[:3])) == 3 and len(set(generic[:3])) == 1
    assert specific[0] == "c1ccccc1" and generic[0] == "C1CCCCC1" and generic[3] == "" == specific[3]
