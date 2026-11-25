"""qsartools.standardize: the standardization sequence and the duplicate policy built on it."""
import numpy as np
import pytest
from rdkit import Chem

from qsartools.standardize import duplicate_groups, is_mixture, standard_mol, standard_smiles

# Written three ways: as supplied, as a protonated form, and as a salt of the same acid
ACID = "CC(=O)Oc1ccccc1C(=O)O"
ACID_SALT = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
ACID_ANION = "CC(=O)Oc1ccccc1C(=O)[O-]"
# The two tautomers of 2-pyridone, which RDKit maps to one canonical form
LACTAM = "O=c1cccc[nH]1"
LACTIM = "Oc1ccccn1"
# One stereocentre, specified both ways and left unspecified
R_FORM = "C[C@H](O)c1ccccc1"
S_FORM = "C[C@@H](O)c1ccccc1"
FLAT_FORM = "CC(O)c1ccccc1"


def test_largest_fragment_and_charge_are_standardized():
    assert standard_smiles([ACID, ACID_SALT, ACID_ANION]).tolist() == [Chem.MolToSmiles(standard_mol(ACID))] * 3


def test_tautomers_map_to_one_structure():
    one, two = standard_smiles([LACTAM, LACTIM])
    assert one == two


def test_stereochemistry_is_kept_unless_asked_otherwise():
    with_stereo = standard_smiles([R_FORM, S_FORM, FLAT_FORM])
    assert with_stereo[0] != with_stereo[1], "enantiomers must keep different structures"
    assert with_stereo[2] not in (with_stereo[0], with_stereo[1])
    without = standard_smiles([R_FORM, S_FORM, FLAT_FORM], keep_stereo=False)
    assert len(set(without)) == 1


def test_unparsable_smiles_becomes_empty_and_never_merges():
    assert standard_smiles(["not_a_molecule"]).tolist() == [""]
    groups = duplicate_groups(["not_a_molecule", "also_bad"], values=[1.0, 1.0], tolerance=0.1)
    assert len(set(groups.tolist())) == 2


def test_salt_is_not_a_mixture_but_two_different_largest_fragments_are():
    assert is_mixture([ACID, ACID_SALT, R_FORM]).tolist() == [False, False, False]
    assert is_mixture([f"{R_FORM}.{S_FORM}"]).tolist() == [True]


def test_tautomer_and_salt_twins_are_one_compound():
    groups = duplicate_groups([LACTAM, LACTIM, ACID, ACID_SALT], values=[5.0, 7.0, 1.0, 2.0], tolerance=0.0)
    assert groups[0] == groups[1], "tautomers are one compound whatever their values"
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_unspecified_record_joins_a_specified_one_only_when_the_values_agree():
    close = duplicate_groups([R_FORM, FLAT_FORM], values=[6.0, 6.0], tolerance=1e-6)
    assert close[0] == close[1], "an unspecified copy of the same measurement is the same record"
    apart = duplicate_groups([R_FORM, FLAT_FORM], values=[6.0, 7.5], tolerance=1e-6)
    assert apart[0] != apart[1], "an unspecified record of a different potency is its own datum"


def test_distinct_stereoisomers_are_never_merged():
    groups = duplicate_groups([R_FORM, S_FORM], values=[6.0, 6.0], tolerance=10.0)
    assert groups[0] != groups[1]


def test_groups_are_numbered_by_first_appearance():
    groups = duplicate_groups([S_FORM, R_FORM, S_FORM], values=[1.0, 2.0, 1.0])
    assert groups.tolist() == [0, 1, 0]


def test_values_are_optional():
    groups = duplicate_groups([LACTAM, LACTIM, R_FORM, FLAT_FORM])
    assert groups[0] == groups[1]
    assert groups[2] != groups[3], "without values an unspecified record cannot be shown to be a copy"


@pytest.mark.parametrize("func", [standard_smiles, is_mixture])
def test_empty_input_is_accepted(func):
    assert len(func([])) == 0
    assert isinstance(func([]), np.ndarray)
