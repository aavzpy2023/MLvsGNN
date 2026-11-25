"""Train/test partitions for molecular data: repeated random K-fold, repeated scaffold-grouped K-fold and a hold-out split.

A molecule's scaffold is its Bemis-Murcko framework (Bemis & Murcko, 1996, J. Med. Chem. 39:2887-2893): its ring systems
and the linkers that join them, with the side chains removed. They analysed frameworks at two levels, as molecular
graphs only (without regard to atom type, hybridization and bond order) and with those properties considered; both are
offered. Bemis & Murcko describe frameworks, not splits: grouping molecules by framework for cross-validation, and the
way the groups are dealt out to the folds below, are choices of this package.

All functions return positional indices into the input list, so the same partitions can be reused by every model that is
compared (paired evaluation).
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import RepeatedKFold, train_test_split

from qsartools.featurization import morgan_fingerprints
from qsartools.standardize import standard_smiles


def murcko_scaffolds(smiles, generic=False, standardize=True):
    """Bemis-Murcko framework SMILES (without stereochemistry) of each molecule, as an array of strings.

    Acyclic molecules have the empty scaffold "" and therefore all share one group; a SMILES that cannot be parsed also
    gets "".

    Args:
        smiles: sequence of SMILES strings.
        generic: False keeps atom types, hybridization and bond orders (the second level of Bemis & Murcko, 2506
            frameworks in their 5120 drugs); True reduces the framework to its molecular graph, every atom becoming a
            carbon and every bond single (their first level, 1179 frameworks), which groups more molecules together.
        standardize: True takes the framework of the standardized structure (qsartools.standardize), so that two
            records written as different tautomers, charge states or salts of one compound get one scaffold and
            therefore one group. False takes the framework of the string as supplied, which is what a scaffold split
            groups by when the table has not been standardized.
    """
    keys = standard_smiles(smiles, keep_stereo=False) if standardize else smiles
    out = []
    for s in keys:
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            out.append("")
            continue
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        out.append(Chem.MolToSmiles(scaffold, isomericSmiles=False))
    return np.array(out)


def scaffold_repeated_kfold(smiles, n_splits=5, n_repeats=5, seed=42):
    """Repeated scaffold-grouped K-fold: every molecule sharing a scaffold falls in the same fold, so no scaffold is in both
    the training and the test part of a split. In each repeat the scaffolds are visited in a random order and each is
    assigned to the currently smallest fold. The frameworks are those of the standardized structures
    (`murcko_scaffolds` with its default), so two records of one compound written as different tautomers cannot be
    dealt into different folds. Yields (train_idx, test_idx), both sorted, repeat by repeat.

    Args:
        smiles: sequence of SMILES strings; the indices refer to positions in it.
        n_splits: number of folds per repeat (K).
        n_repeats: number of repeats, each with a different random order of the scaffolds.
        seed: seed of the numpy RandomState that orders the scaffolds.
    """
    groups = murcko_scaffolds(smiles)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.RandomState(seed)
    for _ in range(n_repeats):
        folds = [[] for _ in range(n_splits)]
        for g in rng.permutation(unique):
            min(folds, key=len).extend(members[g])
        for k in range(n_splits):
            test = np.sort(np.array(folds[k]))
            train = np.sort(np.concatenate([np.array(folds[j]) for j in range(n_splits) if j != k]))
            yield train, test


def random_repeated_kfold(n_samples, n_splits=5, n_repeats=5, seed=42):
    """Repeated random K-fold (scikit-learn RepeatedKFold). Yields (train_idx, test_idx), repeat by repeat.

    Args:
        n_samples: number of samples; the indices run from 0 to n_samples - 1.
        n_splits: number of folds per repeat (K).
        n_repeats: number of repeats, each with a different shuffle.
        seed: random_state of RepeatedKFold.
    """
    yield from RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(np.zeros(n_samples))


def fingerprint_groups(smiles, radius=2, n_bits=2048):
    """Group label per molecule: a string standing for the binary Morgan fingerprint it maps to, so that molecules
    with one feature vector share a label. Unparsable SMILES get a label of their own.

    Two different compounds can map to one binary fingerprint, and a split that separates them asks a model for two
    answers from one input while showing it one of them. It happens in two ways here: the fingerprint carries no
    chirality, so stereoisomers coincide, and it records which substructures occur rather than how many, so
    homologues that differ only in the length of a chain coincide as well.

    Args:
        smiles: sequence of SMILES strings.
        radius: radius of the Morgan fingerprint whose equivalence classes define the groups.
        n_bits: length of that fingerprint.
    """
    fingerprints = morgan_fingerprints(smiles, radius=radius, n_bits=n_bits, on_invalid="fill")
    # An unparsable SMILES is filled with zeros, which is not a feature vector it shares with anything
    labels = [fingerprints[i].tobytes() if Chem.MolFromSmiles(s) is not None else f"<unparsable {i}>"
              for i, s in enumerate(smiles)]
    return np.array(labels, dtype=object)


def grouped_repeated_kfold(groups, n_splits=5, n_repeats=5, seed=42):
    """Repeated random K-fold over groups instead of rows: every row of a group lands in the same fold. Yields
    (train_idx, test_idx), both sorted, repeat by repeat.

    The partition is RepeatedKFold over the distinct groups, in order of first appearance, so with one row per group
    it is the row-level partition of `random_repeated_kfold` and folds differ in size by as much as the groups do.

    Args:
        groups: sequence of group labels, one per row; rows sharing a label are never split.
        n_splits: number of folds per repeat (K).
        n_repeats: number of repeats, each with a different shuffle.
        seed: random_state of RepeatedKFold over the groups.
    """
    groups = np.asarray(groups)
    if len(groups) == 0:
        return
    order = {}
    for g in groups:
        order.setdefault(g, len(order))
    index = np.array([order[g] for g in groups])
    members = [np.flatnonzero(index == i) for i in range(len(order))]
    for train, test in RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(
            np.zeros(len(order))):
        yield (np.sort(np.concatenate([members[i] for i in train])),
               np.sort(np.concatenate([members[i] for i in test])))


def outer_splits(smiles, n_splits=5, n_repeats=5, seed=42, kind="random"):
    """Repeated K-fold over the molecules `smiles`. Yields (train_idx, test_idx), repeat by repeat.

    Both kinds group the molecules that a model cannot tell apart rather than dealing out rows. "random" groups the
    molecules that share a binary Morgan fingerprint (`fingerprint_groups`): they are different compounds with
    different potencies, so the table keeps them, but splitting such a pair between the training and the test part
    would ask a model to predict two answers from one input while showing it one of them. "scaffold" groups by
    Bemis-Murcko framework, which is coarser and already keeps those molecules together.

    The grouping is the same for every representation, so the folds stay identical across models and the comparison
    stays paired, and it is the fingerprint of the deployed model that defines it. For a representation that does
    resolve those molecules, such as the RDKit descriptors or a graph network, the grouping is a constraint that is
    not needed rather than one that flatters it.

    Args:
        smiles: sequence of SMILES strings; the indices refer to positions in it.
        n_splits: number of folds per repeat (K).
        n_repeats: number of repeats.
        seed: random seed of the partition.
        kind: "random" (grouped_repeated_kfold over fingerprint_groups) or "scaffold" (scaffold_repeated_kfold).
    """
    if kind == "scaffold":
        yield from scaffold_repeated_kfold(smiles, n_splits, n_repeats, seed)
    elif kind == "random":
        yield from grouped_repeated_kfold(fingerprint_groups(smiles), n_splits, n_repeats, seed)
    else:
        raise ValueError(f"Unknown split kind '{kind}' (expected 'random' or 'scaffold')")


def holdout_split(n_samples, test_size=0.15, seed=42, groups=None):
    """One random hold-out partition (scikit-learn train_test_split on positions). Returns (train_idx, test_idx).

    Args:
        n_samples: number of samples; the indices run from 0 to n_samples - 1.
        test_size: fraction (float in (0, 1)) or number (int) of the units placed in the test part. The units are the
            samples, or the groups when `groups` is given.
        seed: random_state of train_test_split.
        groups: optional group label per sample. Samples sharing a label stay on the same side, for the same reason
            the outer folds group them (`outer_splits`): a model shown one of two samples it cannot tell apart would
            be asked for the other's answer. None partitions the samples themselves.
    """
    if groups is None:
        return train_test_split(np.arange(n_samples), test_size=test_size, random_state=seed)
    groups = np.asarray(groups)
    if len(groups) != n_samples:
        raise ValueError(f"groups has {len(groups)} labels for {n_samples} samples")
    order = {}
    for g in groups:
        order.setdefault(g, len(order))
    index = np.array([order[g] for g in groups])
    train_groups, test_groups = train_test_split(np.arange(len(order)), test_size=test_size, random_state=seed)
    return (np.sort(np.concatenate([np.flatnonzero(index == i) for i in train_groups])),
            np.sort(np.concatenate([np.flatnonzero(index == i) for i in test_groups])))
