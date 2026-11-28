"""What the equivalence conclusions owe to the margin they were tested against.

Every equivalence in this study is declared against a margin that no standard fixes and that was chosen while the
data were being analysed. A reader cannot tell from a single p value how much of the conclusion is the data and how
much is that choice, so this step repeats every equivalence test at a narrower and a wider margin and reports the
three side by side.

Nothing is fitted here. Each model already wrote its per-fold scores on the shared outer folds, so the test is
arithmetic over files that exist, and the step costs seconds.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths_config import CHECKPOINT_FILE, GNN_TUNED_CHECKPOINT, LATEX_DIR, LOGS_DIR, RESULTS_DIR
from logger_utils import setup_logger, explain
from nb_stats import EQUIVALENCE_MARGIN_MAE, EQUIVALENCE_MARGIN_R2
from qsartools import latex
from qsartools.stats import corrected_ttest

OUT_CSV = os.path.join(RESULTS_DIR, "25_equivalence_margin_sensitivity.csv")
LATEX_MARGIN = os.path.join(LATEX_DIR, "margin_variables.tex")
LATEX_MARGIN_TABLE = os.path.join(LATEX_DIR, "margin_sensitivity_table.tex")

NARROW, WIDE = 0.025, 0.10
# The reference every neural model is compared with, and the representation labels of the classical pairs
REFERENCE_MODE = "morgan"
MODE_DISPLAY = {"morgan": "Morgan", "rdkit2d": "RDKit 2D", "rdkit2d_fp": "RDKit 2D+FP",
                "rdkit2d3d_fp": "RDKit 2D+3D+FP"}
# Per-fold scores of every neural model, written by the step named in the file name
NEURAL = [("D-MPNN, default", "09_gnn_fold_scores.csv"),
          ("D-MPNN, tuned", os.path.basename(GNN_TUNED_CHECKPOINT)),
          ("D-MPNN initialized from CheMeleon", "19_chemeleon_fold_scores.csv"),
          ("Ensemble of 5 D-MPNN", "19_dmpnn_ens5_fold_scores.csv"),
          ("D-MPNN with RDKit 2D descriptors", "19_dmpnn_rdkit_fold_scores.csv"),
          ("MLP on ECFP4", "19_mlp_ecfp_fold_scores.csv"),
          ("Original deep ensemble, baseline", "17_dnn_baseline_fold_scores.csv"),
          ("Original deep ensemble, full", "17_dnn_full_fold_scores.csv")]
METRIC = (("RTwo", "$R^2$", "R2", "R2_outer", EQUIVALENCE_MARGIN_R2),
          ("Mae", "MAE", "MAE", "MAE_outer", EQUIVALENCE_MARGIN_MAE))


def margins_of(default):
    """The three margins a conclusion is reported against, narrowest first."""
    return (NARROW, default, WIDE)


def test_at_margins(diff, n_train, n_test, default):
    """Mean difference and the TOST p value at each margin."""
    row = {"mean_diff": float(np.mean(diff))}
    for margin in margins_of(default):
        row[f"p_equiv_{margin}"] = corrected_ttest(diff, n_train, n_test, margin=margin)["p_equiv"]
    return row


def paired(a, b, col_a, col_b):
    """Per-fold differences of two models scored on the same outer folds, checked through the test-fold sizes."""
    a, b = a.sort_values("Fold").reset_index(drop=True), b.sort_values("Fold").reset_index(drop=True)
    if len(a) != len(b) or not (a["N_test"].values == b["N_test"].values).all():
        return None
    return a[col_a].values - b[col_b].values, a["N_train"].mean(), a["N_test"].mean()


def comparisons(checkpoint):
    """One record per comparison and metric: every neural model against the reference representation, and every pair
    of representations."""
    rows = []
    reference = checkpoint[checkpoint["Mode"] == REFERENCE_MODE]
    for name, filename in NEURAL:
        path = os.path.join(RESULTS_DIR, filename)
        if not os.path.exists(path):
            print(f"  [WARNING] {filename} is missing; '{name}' is left out of the table.")
            continue
        scores = pd.read_csv(path)
        for tag, _, s_col, c_col, default in METRIC:
            pair = paired(scores, reference, s_col, c_col)
            if pair is None:
                print(f"  [WARNING] folds of '{name}' do not match the reference; comparison skipped.")
                continue
            diff, n_train, n_test = pair
            rows.append({"Block": "neural", "Comparison": f"{name} vs {MODE_DISPLAY[REFERENCE_MODE]} ensemble",
                         "Metric": tag, **test_at_margins(diff, n_train, n_test, default)})
    modes = [m for m in MODE_DISPLAY if m in set(checkpoint["Mode"])]
    for a, b in itertools.combinations(modes, 2):
        for tag, _, _, c_col, default in METRIC:
            pair = paired(checkpoint[checkpoint["Mode"] == a], checkpoint[checkpoint["Mode"] == b], c_col, c_col)
            if pair is None:
                continue
            diff, n_train, n_test = pair
            rows.append({"Block": "classical", "Comparison": f"{MODE_DISPLAY[a]} vs {MODE_DISPLAY[b]}",
                         "Metric": tag, **test_at_margins(diff, n_train, n_test, default)})
    return pd.DataFrame(rows)


def fmt_p(value):
    """A p below the third decimal prints as a bound, not as 0.000."""
    return "$<0.001$" if value < 0.001 else f"{value:.3f}"


def write_table(df):
    """One row per comparison and metric, with the TOST p value at each margin. Equivalence at the 5\\% level is
    declared when the p value is below 0.05, so the columns show directly which conclusions the margin decides."""
    # One header serves both metric blocks, which holds only while the two default margins coincide.
    assert EQUIVALENCE_MARGIN_R2 == EQUIVALENCE_MARGIN_MAE, "the table prints one middle column for both metrics"
    cols = latex.RAGGED_X + "rrrr"
    lines = ["% Auto-generated by 25_equivalence_margin_sensitivity.py",
             latex.tabular_open(cols), "\\toprule",
             "\\textbf{Comparison} & $\\Delta$ & \\multicolumn{3}{c}{$p_{\\mathrm{equiv}}$ at margin} \\\\",
             f"& & ${NARROW:.3f}$ & ${EQUIVALENCE_MARGIN_R2:.2f}$ & ${WIDE:.2f}$ \\\\", "\\midrule"]
    for tag, display, _, _, default in METRIC:
        block = df[df["Metric"] == tag]
        if block.empty:
            continue
        lines.append(f"\\multicolumn{{5}}{{@{{}}l@{{}}}}{{\\textbf{{{display}}}}} \\\\")
        for r in block.to_dict("records"):
            ps = " & ".join(fmt_p(r[f"p_equiv_{m}"]) for m in margins_of(default))
            lines.append(f"\\quad {r['Comparison']} & ${r['mean_diff']:+.3f}$ & {ps} \\\\")
    lines += ["\\bottomrule", latex.tabular_close(cols)]
    with open(LATEX_MARGIN_TABLE, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[EXPORT] Margin sensitivity table saved to {LATEX_MARGIN_TABLE}", flush=True)


def write_macros(df):
    """The numbers the manuscript states: the two extra margins, how many comparisons reach equivalence at each of the
    three, and the headline comparison at all three."""
    values = {"MarginNarrow": f"{NARROW:.3f}", "MarginWide": f"{WIDE:.2f}"}
    for tag, _, _, _, default in METRIC:
        block = df[df["Metric"] == tag]
        values[f"MarginNTested{tag}"] = len(block)
        for label, margin in zip(("Narrow", "Default", "Wide"), margins_of(default)):
            values[f"MarginNReached{label}{tag}"] = int((block[f"p_equiv_{margin}"] < 0.05).sum())
        head = block[block["Comparison"].str.startswith("D-MPNN initialized from CheMeleon")]
        if not head.empty:
            r = head.iloc[0]
            for label, margin in zip(("Narrow", "Default", "Wide"), margins_of(default)):
                values[f"MarginChemeleonP{label}{tag}"] = f"{r[f'p_equiv_{margin}']:.3f}"
    os.makedirs(LATEX_DIR, exist_ok=True)
    with open(LATEX_MARGIN, "w", encoding="utf-8") as fh:
        fh.write(latex.format_macros(values, header="Auto-generated by 25_equivalence_margin_sensitivity.py; what the "
                                                    "equivalence conclusions owe to the margin"))
    print(f"[EXPORT] {len(values)} margin variables saved to {LATEX_MARGIN}")
    for name, value in values.items():
        print(f"  {name:<28} {value}")


def main():
    setup_logger(os.path.join(LOGS_DIR, "25_equivalence_margin_sensitivity.log"))
    print("=" * 105)
    print("25_equivalence_margin_sensitivity.py — every equivalence test repeated at a narrower and a wider margin")
    print("=" * 105)
    explain("What this step does", f"""
        An equivalence test asks whether two models differ by less than a margin that the analyst chooses; no standard
        fixes it for R2 or for a pIC50 error, and a wider margin makes equivalence easier to declare. This step repeats
        every equivalence test of the study at {NARROW}, at the {EQUIVALENCE_MARGIN_R2} the manuscript uses and at
        {WIDE}, so a reader can see which conclusions hold across that range and which depend on the choice. No model
        is fitted: the per-fold scores were written by the steps that produced them.
    """)
    if not os.path.exists(CHECKPOINT_FILE):
        print(f"[ERROR] {CHECKPOINT_FILE} not found. Run 01_nested_cv_stacking.py first.")
        raise SystemExit(1)
    df = comparisons(pd.read_csv(CHECKPOINT_FILE))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n[EXPORT] {len(df)} comparisons saved to {OUT_CSV}\n")
    print(df.round(4).to_string(index=False))
    write_table(df)
    write_macros(df)
    print("[DONE] 25_equivalence_margin_sensitivity.py complete.")


if __name__ == "__main__":
    main()
