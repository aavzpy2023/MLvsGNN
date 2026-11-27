"""
23_leakage_ladder_generalized.py — What each leakage mechanism buys, across the MoleculeACE targets.

The ladder of step 16 prices the leaks of one published pipeline on one target, with that pipeline's own network.
This prices the same mechanisms on a classical learner over the external targets prepared by step 20, so the result
is a property of the mechanisms and not of one study: the published pipeline becomes a worked example of behaviour
measured here on twelve data sets.

Five mechanisms, descending from the fully leaky protocol to the honest one. The first three are protocol and are
switched inside one evaluation (qsartools.leakage); the last two are the input, so each is a separate run on a
different table or different folds, scored on the evaluation set the variants share:

  P1  the imputer and the scaler are fitted on every row, test rows included
  P2  feature importance is measured on the rows the model is then scored on
  P3  the candidate kept is the one that scores best on the test rows
  D1  duplicate records left in the table (the same compound under two identifiers)
  D2  rows the representation cannot tell apart dealt into different folds

P3 is a maximum over the candidates tried, so its price depends on how large the search is: --candidates deployed
offers seven, --candidates all41 the forty-one combinations of step 01. Running both prices the same mechanism in a
small and a large search, which is the quantity a reader with an automated model search needs.

Input : data/moleculeace/<dataset>.csv and index.csv (step 20)
Output: results/23_leakage_ladder_generalized.csv — one row per target, rung, evaluation set and fold
Only CSV files are written. Not registered in run_pipeline.py: run it with
    python scripts/23_leakage_ladder_generalized.py --targets CHEMBL2835_Ki --repeats 1 --jobs 4
    python scripts/23_leakage_ladder_generalized.py --candidates all41 --targets CHEMBL2835_Ki --jobs 46
"""
import argparse
import os
import sys

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from paths_config import DATA_DIR, LOGS_DIR, RANDOM_STATE, RESULTS_DIR, CFG
from logger_utils import setup_logger, explain
from qsartools.featurization import morgan_fingerprints, rdkit_2d_descriptors
from qsartools.leakage import ladder, paired_splits
from qsartools.models import base_regressors, combination_id, model_combinations, stacking_regressor
from qsartools.splits import fingerprint_groups, grouped_repeated_kfold
from qsartools.standardize import duplicate_groups

MOLECULEACE_DIR = os.path.join(DATA_DIR, "moleculeace")
INDEX_CSV = os.path.join(MOLECULEACE_DIR, "index.csv")
OUT_CSV = os.path.join(RESULTS_DIR, "23_leakage_ladder_generalized.csv")
TARGET = "pIC50 Value"
DEPLOYED_MEMBERS = ("RF", "XGB", "SVM")
# Removing one mechanism per rung, so the price of a mechanism is the drop from its rung to the next
PROTOCOL_RUNGS = {
    "P0_all_leaks": ["preprocess_before_split", "select_on_test", "tune_on_test"],
    "P1_no_preprocess_leak": ["select_on_test", "tune_on_test"],
    "P2_no_selection_leak": ["tune_on_test"],
    "P3_no_tuning_leak": [],
}


def candidate_models(seed, n_estimators, candidate_set):
    """The models the choice of model picks between.

    Choosing on the test rows keeps whichever candidate scores best on them, so it is a maximum over candidates and
    grows with how many were tried: the same mechanism costs more in a larger search. The two sets here measure that,
    "deployed" being a small search and "all41" the one step 01 actually performs.

    Args:
        seed: random_state of every candidate that takes one.
        n_estimators: trees of the ensemble members.
        candidate_set: "deployed" for the six base regressors plus the deployed stacking (seven candidates), or
            "all41" for every combination of one to three base regressors, as step 01 searches (a combination of one
            member is that model itself).
    """
    singles = base_regressors(n_estimators=n_estimators, seed=seed, n_jobs=1)
    if candidate_set == "deployed":
        candidates = dict(singles)
        candidates["+".join(DEPLOYED_MEMBERS)] = stacking_regressor(
            {name: singles[name] for name in DEPLOYED_MEMBERS}, cv=5, seed=seed)
        return candidates
    if candidate_set == "all41":
        return {combination_id(combo): stacking_regressor(combo, cv=5, seed=seed)
                for combo in model_combinations(singles, max_size=3)}
    raise ValueError(f"Unknown candidate set '{candidate_set}' (expected 'deployed' or 'all41')")


def features(smiles, representation, n_jobs):
    """Feature matrix and whether its columns are binary.

    Args:
        smiles: sequence of SMILES strings.
        representation: "rdkit2d" for the continuous descriptors, where imputation and scaling are part of the
            protocol and the preprocessing leak can act, or "morgan" for the binary fingerprint.
        n_jobs: processes used by the descriptor calculation.
    """
    if representation == "rdkit2d":
        return rdkit_2d_descriptors(smiles, n_jobs=n_jobs), False
    if representation == "morgan":
        return morgan_fingerprints(smiles).astype(float), True
    raise ValueError(f"Unknown representation '{representation}' (expected 'rdkit2d' or 'morgan')")


def preprocessing(is_binary):
    """The transformer whose fit the P1 mechanism moves, or None when the representation needs none.

    Args:
        is_binary: True for fingerprint bits, which are neither imputed nor scaled, so P1 cannot act on them.
    """
    if is_binary:
        return None
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])


def one_target(dataset, args):
    """Every rung of the ladder for one target. Returns a DataFrame with the columns written to OUT_CSV.

    Args:
        dataset: file stem of the target under data/moleculeace (e.g. "CHEMBL2835_Ki").
        args: parsed command line (repeats, folds, representation, jobs, trees, importance_repeats).
    """
    raw = pd.read_csv(os.path.join(MOLECULEACE_DIR, f"{dataset}.csv")).dropna(subset=["Smiles", TARGET])
    raw = raw.reset_index(drop=True)

    # The honest table: one row per compound, as step 00 builds it for the main data set
    compound = duplicate_groups(raw["Smiles"], raw[TARGET], tolerance=1e-6)
    collapsed_target = pd.Series(raw[TARGET].to_numpy()).groupby(compound).mean()
    keep = (~pd.Series(compound).duplicated(keep="first")).to_numpy()
    collapsed = raw[keep].reset_index(drop=True)
    collapsed[TARGET] = [collapsed_target[c] for c in compound[keep]]
    print(f"  {dataset}: {len(raw)} records -> {len(collapsed)} compounds "
          f"({len(raw) - len(collapsed)} duplicate records)", flush=True)

    singles = base_regressors(n_estimators=args.trees, seed=RANDOM_STATE, n_jobs=1)
    estimator = stacking_regressor({n: singles[n] for n in DEPLOYED_MEMBERS}, cv=5, seed=RANDOM_STATE)
    candidates = candidate_models(RANDOM_STATE, args.trees, args.candidates)
    blocks = []

    def run(table, splits, rungs, variant, eval_mask=None):
        X, is_binary = features(table["Smiles"].tolist(), args.representation, args.jobs)
        scores = ladder(estimator, X, table[TARGET].to_numpy(dtype=float), splits, rungs,
                        preprocessor=preprocessing(is_binary), select_features=True, candidates=candidates,
                        eval_mask=eval_mask, inner_folds=args.folds, importance_repeats=args.importance_repeats,
                        seed=RANDOM_STATE, n_jobs=args.jobs)
        blocks.append(scores.assign(target=dataset, variant=variant, n_rows=len(table),
                                    candidate_set=args.candidates, n_candidates=len(candidates)))
        for rung in rungs:
            mean = scores[scores["Rung"] == rung]["R2"].mean()
            print(f"    {variant:16s} {rung:24s} R2 = {mean:.4f}", flush=True)

    groups = fingerprint_groups(collapsed["Smiles"].tolist())
    grouped = list(grouped_repeated_kfold(groups, args.folds, args.repeats, RANDOM_STATE))
    run(collapsed, grouped, PROTOCOL_RUNGS, "honest_table")

    # D1 and D2 are the input, not the protocol, so they are measured by a pair of runs rather than a switch. The
    # pair shares its partition and its test rows: only the training side differs, by the rows that are near-copies
    # of a test row. Comparing a grouped partition with an ungrouped one instead would compare two different
    # partitions, and over five folds that difference is noise an order above the mechanism.
    for name, key, table in (("D1_duplicates_kept", compound, raw),
                             ("D2_twins_split", groups, collapsed)):
        if len(set(key)) == len(key):
            print(f"    {name}: no two rows share a key on this target; not measured", flush=True)
            continue
        leaky, honest = paired_splits(key, args.folds, args.repeats, RANDOM_STATE)
        run(table, leaky, {name: []}, "near_copy_in_train")
        run(table, honest, {f"{name}_removed": []}, "near_copy_removed")

    return pd.concat(blocks, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--targets", default="all", help="comma-separated dataset stems, or 'all'")
    ap.add_argument("--representation", default="rdkit2d", choices=("rdkit2d", "morgan"))
    ap.add_argument("--folds", type=int, default=5, help="outer folds per repeat, and inner folds")
    ap.add_argument("--repeats", type=int, default=1, help="repeats of the outer partition")
    ap.add_argument("--importance-repeats", type=int, default=5, dest="importance_repeats")
    ap.add_argument("--trees", type=int, default=CFG["N_ESTIMATORS_TREES"], help="trees of the ensemble members")
    ap.add_argument("--candidates", default="deployed", choices=("deployed", "all41"),
                    help="how large the search the test rows are allowed to choose from is")
    ap.add_argument("--jobs", type=int, default=4, help="processes of the importance and descriptor calculations")
    args = ap.parse_args()

    setup_logger(os.path.join(LOGS_DIR, "23_leakage_ladder_generalized.log"))
    explain("What this step does", """
        Prices five ways of letting the test rows influence a benchmark, on the external targets of step 20. Three are
        protocol (preprocessing fitted on every row, importance measured on the rows that are scored, the model
        chosen by its test score) and two are the input (duplicate records kept, and rows the representation cannot
        tell apart dealt into different folds). Each rung removes one of them, so the price of a mechanism is the
        drop from its rung to the next, in the same R2 the paper reports.
    """)

    index = pd.read_csv(INDEX_CSV)
    datasets = list(index["dataset"]) if args.targets == "all" else args.targets.split(",")
    unknown = sorted(set(datasets) - set(index["dataset"]))
    if unknown:
        sys.exit(f"Unknown target(s) {unknown}; {INDEX_CSV} lists {list(index['dataset'])}")
    print(f"[INFO] {len(datasets)} target(s) | {args.representation} | {args.folds}x{args.repeats} outer folds | "
          f"jobs={args.jobs}", flush=True)

    tables = [one_target(dataset, args) for dataset in datasets]
    out = pd.concat(tables, ignore_index=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"[EXPORT] {len(out)} rows -> {os.path.relpath(OUT_CSV, os.path.dirname(RESULTS_DIR))}", flush=True)

    summary = out.groupby(["variant", "Rung"])["R2"].agg(["mean", "std", "count"])
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
