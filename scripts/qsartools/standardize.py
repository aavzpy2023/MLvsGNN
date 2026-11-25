"""Structure standardization and the duplicate policy that follows from it.

Two records can describe one compound without sharing a SMILES string: a tautomer written differently, a protonated
form, a salt of the same acid, or a copy whose stereochemistry was never specified. Deduplicating on the canonical
SMILES of the string as supplied therefore leaves such pairs in the table, and a pair split between the training and
the test part of a fold hands the model the answer.

The standardization applied here is the usual sequence for bioactivity data (Fourches et al., 2010, J. Chem. Inf.
Model. 50:1189-1204): keep the largest organic fragment, neutralize it, and map it to the canonical tautomer of
RDKit's MolStandardize. Stereochemistry is deliberately NOT discarded, because enantiomers and E/Z isomers are
different compounds and their potencies differ; what the policy below does instead is treat a record whose
stereochemistry is unspecified as a copy of a specified one only when the two measurements agree.
"""
import functools

import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


def _parse(smiles):
    return Chem.MolFromSmiles(smiles)


def standard_mol(smiles):
    """The standardized molecule of a SMILES string, or None if RDKit cannot parse it.

    Args:
        smiles: one SMILES string.
    """
    mol = _parse(smiles)
    if mol is None:
        return None
    return _TAUTOMERS.Canonicalize(_UNCHARGER.uncharge(_LARGEST_FRAGMENT.choose(mol)))


@functools.lru_cache(maxsize=None)
def _standard_pair(smiles):
    """The standardized structure written with and without stereochemistry. Cached: canonicalizing tautomers is the
    expensive part of this module and a caller asks for both forms of the same table repeatedly.

    Args:
        smiles: one SMILES string.
    """
    mol = standard_mol(smiles)
    if mol is None:
        return "", ""
    return Chem.MolToSmiles(mol), Chem.MolToSmiles(mol, isomericSmiles=False)


def standard_smiles(smiles, keep_stereo=True):
    """Standardized SMILES of each molecule, as an array of strings; an unparsable SMILES becomes "".

    Args:
        smiles: sequence of SMILES strings.
        keep_stereo: True writes the stereochemistry of the standardized structure, so that enantiomers and E/Z
            isomers keep different strings; False writes the constitution only, which is the key under which a record
            with unspecified stereochemistry meets its specified counterpart.
    """
    return np.array([_standard_pair(s)[0 if keep_stereo else 1] for s in smiles])


def is_mixture(smiles):
    """Whether each record describes a mixture of two or more different compounds, as a boolean array.

    A salt or a solvate is not a mixture in this sense: its counterion is smaller than the compound and
    `standard_mol` discards it. What this detects is a record whose largest fragments tie in heavy-atom count yet are
    different structures, for example a 1:1 mixture of two stereoisomers. Such a record has no single structure to
    represent it, so it cannot be featurized as one compound.

    Args:
        smiles: sequence of SMILES strings.
    """
    out = []
    for s in smiles:
        mol = _parse(s)
        if mol is None:
            out.append(False)
            continue
        fragments = Chem.GetMolFrags(mol, asMols=True)
        if len(fragments) < 2:
            out.append(False)
            continue
        sizes = [f.GetNumHeavyAtoms() for f in fragments]
        largest = [f for f, n in zip(fragments, sizes) if n == max(sizes)]
        out.append(len({Chem.MolToSmiles(f) for f in largest}) > 1)
    return np.array(out)


def duplicate_groups(smiles, values=None, tolerance=0.0):
    """Index of the compound each record describes, as an integer array: records sharing an index are one compound.

    The policy has three parts:

    - records with the same standardized structure, stereochemistry included, are always one compound (replicate
      measurements, which the caller averages or discards);
    - a record whose stereochemistry is unspecified joins a specified record of the same constitution only when their
      values agree within `tolerance`, which makes it an incompletely specified copy of the same measurement;
      otherwise it stays on its own, because an unspecified record of a different potency is its own datum;
    - two records that specify different stereochemistry are never merged, whatever their values.

    Unparsable SMILES share the empty standardized string and would therefore merge; they are left as groups of their
    own instead, so that a parsing failure cannot silently delete rows.

    Args:
        smiles: sequence of SMILES strings.
        values: sequence of measured values, one per molecule, used to decide whether an unspecified record is a copy
            of a specified one. None merges on structure alone and never merges across specified/unspecified.
        tolerance: largest absolute difference between two values that still counts as the same measurement. The
            default 0.0 requires them to be equal.
    """
    iso = standard_smiles(smiles, keep_stereo=True)
    flat = standard_smiles(smiles, keep_stereo=False)
    group_of = {}
    groups = np.empty(len(iso), dtype=int)
    for i, key in enumerate(iso):
        # An unparsable record gets a negative id, which no structure key can be given, so it stays on its own
        groups[i] = -(i + 1) if key == "" else group_of.setdefault(key, len(group_of))

    if values is not None:
        values = np.asarray(values, dtype=float)
        specified = iso != flat
        for constitution in np.unique(flat[flat != ""]):
            rows = np.flatnonzero(flat == constitution)
            unspecified_groups = {groups[r] for r in rows if not specified[r]}
            specified_groups = sorted({groups[r] for r in rows if specified[r]})
            for g in sorted(unspecified_groups):
                members = np.flatnonzero(groups == g)
                for target in specified_groups:
                    other = np.flatnonzero(groups == target)
                    if abs(values[members].mean() - values[other].mean()) <= tolerance:
                        groups[members] = target
                        break

    # Numbered by first appearance, so that the ids of a report do not move when a row is added at the end
    order, renumbered = {}, np.empty(len(groups), dtype=int)
    for i, g in enumerate(groups):
        renumbered[i] = order.setdefault(g, len(order))
    return renumbered
