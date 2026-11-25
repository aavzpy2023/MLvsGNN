"""
00_prepare_dataset.py — Builds the training sets from the raw curated table.

Input : data/V2-combined_bd_chmbl_unique_full.csv (every curated measurement, including extreme pIC50 values)
Output: *_dedup.csv               main analysis set (pIC50 outside the Tukey fences removed, duplicates collapsed)
        *_dedup_with_outliers.csv sensitivity set (same, but extreme pIC50 values kept; used by steps S01/S02/10)
        *_outliers.csv            the removed extreme values and the fence they violated
        *_duplicates.csv          every duplicated structure, with the row that was kept
Duplicates are rows that describe one compound after standardization (largest fragment, neutralized, canonical
tautomer), which the policy of qsartools.standardize defines; replicate measurements of one compound are averaged.
"""
import os
import sys

import pandas as pd
from rdkit import RDLogger

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths_config import DATA_DIR, LATEX_DATA, LOGS_DIR, RAW_FILE, MAIN_FILE, SENS_FILE
from logger_utils import setup_logger, explain
from qsartools.standardize import duplicate_groups, is_mixture, standard_smiles

RDLogger.DisableLog("rdApp.*")

IQR_FACTOR = 1.5
TARGET = "pIC50 Value"
# Two measurements of one compound that differ by less than this count as the same measurement entered twice
DUPLICATE_TOLERANCE = 1e-6
# Averaging replicates of one compound is sound while they disagree by about as much as the assay does (an order of
# 0.5 log units for IC50 gathered from different sources). Beyond this, averaging would hide a disagreement that
# should be looked at, so the step says so instead of collapsing them quietly.
REPLICATE_MAX_SPREAD = 1.0
STEM = os.path.join(DATA_DIR, "V2-combined_bd_chmbl_unique")
OUTLIERS_CSV = STEM + "_outliers.csv"
DUPLICATES_CSV = STEM + "_duplicates.csv"


def collapse_duplicates(df):
    """Returns (unique rows, duplicate report). The report holds every member of a duplicated group.

    One row survives per compound, as qsartools.standardize.duplicate_groups defines it. The row kept is the one that
    specifies stereochemistry, so the surviving SMILES is the more informative of the pair; among equally specified
    members the first occurrence wins. The target of a group is the mean of its members, which matters only for the
    groups whose replicate measurements disagree: the report gives their spread so the averaging is auditable.
    """
    df = df.copy()
    standardized = standard_smiles(df["Smiles"])
    if (standardized == "").any():
        raise ValueError(f"{int((standardized == '').sum())} SMILES could not be parsed by RDKit")
    df["compound"] = duplicate_groups(df["Smiles"], df[TARGET], tolerance=DUPLICATE_TOLERANCE)
    df["stereo_specified"] = standardized != standard_smiles(df["Smiles"], keep_stereo=False)
    collapsed_target = df.groupby("compound")[TARGET].mean()

    ranked = df.sort_values(["compound", "stereo_specified"], ascending=[True, False], kind="mergesort")
    kept_rows = sorted(ranked.drop_duplicates("compound", keep="first").index)
    report = df[df.duplicated("compound", keep=False)].copy()
    report["group_id"] = report["compound"] + 1
    report["kept"] = report.index.isin(kept_rows)
    report["kept"] = report["kept"].map({True: "KEPT", False: "REMOVED"})
    report["collapsed_pIC50"] = report["compound"].map(collapsed_target)
    report = report[["group_id"] + [c for c in report.columns if c not in ("group_id", "compound")]]

    unique = df.loc[kept_rows].copy()
    unique[TARGET] = unique["compound"].map(collapsed_target)
    return unique.drop(columns=["compound", "stereo_specified"]), report


def curate(raw):
    """Returns (usable rows, dropped mixtures, outlier mask over the usable rows, the Tukey fences).

    The two steps that precede deduplication, in the order that matters: a record describing a mixture of two
    different compounds is dropped first, so that it cannot shift the quantiles, and the fences are then taken from
    the potencies of the records that remain.

    Args:
        raw: the curated raw table, with a Smiles column and the target, and no missing values in either.
    """
    mixtures = raw[is_mixture(raw["Smiles"])]
    usable = raw.drop(index=mixtures.index).reset_index(drop=True)
    q1, q3 = usable[TARGET].quantile([0.25, 0.75])
    low, high = q1 - IQR_FACTOR * (q3 - q1), q3 + IQR_FACTOR * (q3 - q1)
    return usable, mixtures, (usable[TARGET] < low) | (usable[TARGET] > high), (low, high)


def main():
    setup_logger(os.path.join(LOGS_DIR, "00_prepare_dataset.log"))
    explain("What this step does", """
        Builds the two training sets from the raw table. Extreme potencies are those outside Q1 - 1.5*IQR and Q3 + 1.5*IQR
        (Tukey fences) of the pIC50 distribution. They are removed for the main analysis; a second set keeps them so the
        pipeline can later measure how much they change the conclusions (sensitivity analysis, steps S01/S02/10).
        Then records that describe one compound are collapsed to one row, because a duplicate in both the training and
        the test part of a fold would leak the answer. Two records can describe one compound without sharing a SMILES
        string, so they are compared after standardization (largest fragment, neutralized, canonical tautomer) rather
        than as written; the policy is in qsartools.standardize. Records that describe a mixture of two different
        compounds are dropped first, because no single structure represents them.
    """)

    raw = pd.read_csv(RAW_FILE).dropna(subset=["Smiles", TARGET]).reset_index(drop=True)
    n_read = len(raw)
    raw, mixtures, is_out, (low, high) = curate(raw)
    for _, r in mixtures.iterrows():
        print(f"[MIXTURE] cid={r['cid']:.0f} pIC50={r[TARGET]:.3f} describes two different compounds; dropped", flush=True)
    print(f"[DATA] {len(raw)} raw rows | pIC50 Tukey fences [{low:.3f}, {high:.3f}] | {int(is_out.sum())} outside", flush=True)

    outliers = raw[is_out].assign(fence_violated=lambda d: d[TARGET].map(lambda v: "low" if v < low else "high"))
    outliers.to_csv(OUTLIERS_CSV, index=False)
    for _, r in outliers.iterrows():
        print(f"[OUTLIER] cid={r['cid']:.0f} pIC50={r[TARGET]:.3f} ({r['fence_violated']} fence)", flush=True)

    main_set, dup_report = collapse_duplicates(raw[~is_out])
    sens_set, dup_report_all = collapse_duplicates(raw)
    main_set.to_csv(MAIN_FILE, index=False)
    sens_set.to_csv(SENS_FILE, index=False)
    dup_report_all.to_csv(DUPLICATES_CSV, index=False)
    print(f"[DATA] main set: {len(main_set)} rows -> {os.path.basename(MAIN_FILE)}", flush=True)
    print(f"[DATA] sensitivity set (extremes kept): {len(sens_set)} rows -> {os.path.basename(SENS_FILE)}", flush=True)
    print(f"[DATA] {dup_report_all['group_id'].nunique()} duplicated structures "
          f"({int((dup_report_all['kept'] == 'REMOVED').sum())} rows removed) -> {os.path.basename(DUPLICATES_CSV)}", flush=True)
    group_spread = dup_report.groupby("group_id")[TARGET].agg(lambda v: v.max() - v.min())
    for group_id in group_spread[group_spread > REPLICATE_MAX_SPREAD].index:
        members = dup_report[dup_report["group_id"] == group_id]
        print(f"[WARN] group {group_id} averages replicates that disagree by {group_spread[group_id]:.2f} pIC50 units "
              f"(cids {', '.join(f'{c:.0f}' for c in members['cid'])}); check the assays before trusting the mean",
              flush=True)
    values = {"DataNRaw": n_read, "DataNMixtures": len(mixtures), "DataNOutliers": len(outliers),
              "DataNAfterOutliers": int((~is_out).sum()),
              "DataNDuplicatesRemoved": int((~is_out).sum()) - len(main_set), "DataNMain": len(main_set),
              "DataNSensitivity": len(sens_set), "DataNDuplicateGroups": int(dup_report["group_id"].nunique()),
              "DataNReplicatesAveraged": int((group_spread > DUPLICATE_TOLERANCE).sum()),
              "DataDuplicateMaxSpread": f"{group_spread.max():.2f}" if len(group_spread) else "0.00"}
    os.makedirs(os.path.dirname(LATEX_DATA), exist_ok=True)
    with open(LATEX_DATA, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by 00_prepare_dataset.py\n")
        for name, value in values.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")
    if len(sens_set) - len(main_set) != len(outliers):
        print("[WARN] an extreme value is also a duplicate of another row; the two sets differ by a different count "
              "than the number of outliers", flush=True)


if __name__ == "__main__":
    main()
