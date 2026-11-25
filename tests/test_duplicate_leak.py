"""No compound may sit in both the training and the test part of a fold.

This is the regression test of the leak the code audit of 2026-11-11 found (peer_review_myself/code_audit_20261111):
step 00 deduplicated on the canonical SMILES of the string as supplied, which left 42 groups of records that describe
one compound written as a different tautomer, a protonated form, a salt or a copy without stereochemistry. They were
dealt into different folds, and because a tautomer changes the Murcko framework they straddled the scaffold folds too.

The modelling table is rebuilt here from the raw table through step 00's own functions, so the test follows the code
rather than a copy of it. One test compares the rebuilt table with the one in data/, which the pipeline is yet to
regenerate; it is the signal that the re-run is still pending, not a defect of the code.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from qsartools.featurization import morgan_fingerprints  # noqa: E402
from qsartools.splits import murcko_scaffolds, outer_splits  # noqa: E402
from qsartools.standardize import duplicate_groups  # noqa: E402

MAIN_FILE = os.path.join(ROOT, "data", "V2-combined_bd_chmbl_unique_dedup.csv")
RAW_FILE = os.path.join(ROOT, "data", "V2-combined_bd_chmbl_unique_full.csv")


def step00():
    spec = importlib.util.spec_from_file_location("step00", os.path.join(ROOT, "scripts", "00_prepare_dataset.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rebuilt():
    """The main modelling table, rebuilt from the raw table by the curation of step 00."""
    step = step00()
    raw = pd.read_csv(RAW_FILE).dropna(subset=["Smiles", step.TARGET]).reset_index(drop=True)
    usable, _, is_out, _ = step.curate(raw)
    table, _ = step.collapse_duplicates(usable[~is_out])
    return table.reset_index(drop=True)


@pytest.fixture(scope="module")
def compounds(rebuilt):
    return duplicate_groups(rebuilt.Smiles.tolist(), rebuilt["pIC50 Value"], tolerance=1e-6)


def test_every_row_is_a_different_compound(rebuilt, compounds):
    repeated = pd.Series(compounds).value_counts()
    assert (repeated == 1).all(), f"{int((repeated > 1).sum())} compounds still occupy more than one row"


@pytest.mark.parametrize("kind", ["random", "scaffold"])
def test_no_compound_straddles_train_and_test(rebuilt, compounds, kind):
    for train, test in outer_splits(rebuilt.Smiles.tolist(), 5, 5, 42, kind):
        assert not set(compounds[train]) & set(compounds[test])


def test_scaffolds_of_one_compound_cannot_split(rebuilt, compounds):
    """A tautomer changes the framework, so the scaffold split must group by the standardized framework."""
    scaffolds = murcko_scaffolds(rebuilt.Smiles.tolist())
    per_compound = pd.DataFrame({"compound": compounds, "scaffold": scaffolds}).groupby("compound").scaffold.nunique()
    assert (per_compound == 1).all()


@pytest.fixture(scope="module")
def feature_vectors(rebuilt):
    """The rows as a classical model sees them: the Morgan fingerprint is computed without chirality, so a pair that
    differs only in stereochemistry is one input."""
    X = morgan_fingerprints(rebuilt.Smiles.tolist())
    return pd.Series([X[i].tobytes() for i in range(len(X))])


def test_identical_feature_vectors_never_share_a_measurement(rebuilt, feature_vectors):
    """Stereoisomers are different compounds and the table keeps them, which is a decision about chemistry, not a
    leak: what would be a leak is two rows the model cannot tell apart that also carry the same answer."""
    y = rebuilt["pIC50 Value"].to_numpy()
    for _, same_x in feature_vectors.groupby(feature_vectors):
        idx = same_x.index.to_numpy()
        if len(idx) > 1:
            assert np.ptp(y[idx]) > 1e-6, f"rows {idx.tolist()} share a feature vector and a measurement"


@pytest.mark.parametrize("kind", ["random", "scaffold"])
def test_no_feature_vector_straddles_train_and_test(rebuilt, feature_vectors, kind):
    """What the model cannot tell apart must not be split: one input cannot be asked for two answers while one of
    them is on the training side."""
    for train, test in outer_splits(rebuilt.Smiles.tolist(), 5, 5, 42, kind):
        assert not set(feature_vectors[train]) & set(feature_vectors[test])


@pytest.mark.xfail(reason="data/ still holds the table of the pre-fix step 00; the pipeline re-run regenerates it",
                   strict=False)
def test_the_table_in_data_is_the_one_the_code_produces(rebuilt):
    pd.testing.assert_frame_equal(rebuilt, pd.read_csv(MAIN_FILE).reset_index(drop=True))
