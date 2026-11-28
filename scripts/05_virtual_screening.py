import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import warnings
import time
import numpy as np
import pandas as pd
import joblib

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

# ── Configuration and Logging Integration ────────────────────────────────────
from paths_config import *
from logger_utils import setup_logger, explain
from qsartools.applicability_domain import (contains_only_elements, fit_similarity_domain, in_similarity_domain,
                                            nearest_similarity, similarity_to_domain)
from qsartools.featurization import morgan_fingerprints, standardize_ligand
from qsartools.latex import format_macros
from qsartools.ligand_efficiency import ligand_efficiency_metrics
from qsartools.splits import fingerprint_groups, holdout_split
from qsartools.stats import conformal_halfwidth

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings("ignore")

LOG_FILE = os.path.join(LOGS_DIR, "05_virtual_screening.log")
OUTPUT_CSV = FDA_CANDIDATES_CSV


def calibrate_conformal(model, mask, alpha=CONFORMAL_ALPHA):
    """Half-width of the prediction interval of the deployed model, calibrated on the hold-out of step 04.

    That partition is a valid calibration set: the deployed ensemble is fitted on the development part alone, and its
    architecture was fixed by the nested selection of step 01, so no held-out compound took part in building it. The
    residuals are recomputed here with the model that screens the library rather than read from
    04_augmentation_test_predictions.csv, whose Exp B column averages five stochastic fits and would therefore
    calibrate a predictor more stable than the deployed one.

    Args:
        model: the fitted estimator loaded from MODEL_FILE, predicting on the selected bits.
        mask: boolean array over the 2048 fingerprint bits, or None to use all of them.
        alpha: miscoverage of the interval.

    Returns:
        Dict with the half-width, the coverage, the size of the calibration set and its mean absolute residual.
    """
    h = holdout_predictions(model, mask)
    return {"half_width": conformal_halfwidth(h["residuals"], alpha=alpha), "coverage": 100 * (1 - alpha),
            "n_calibration": len(h["test_idx"]), "mae": float(np.abs(h["residuals"]).mean())}


def holdout_predictions(model, mask):
    """The deployed model's residuals on the hold-out of step 04, with the fingerprints and the split behind them.

    Both the conformal calibration and the domain-stratified error need exactly this, and they must agree on which
    molecules are held out, so the split is drawn once here.

    Returns:
        Dict with `dev_idx`, `test_idx`, the full fingerprint matrix `X`, and the residuals on the hold-out.
    """
    df = pd.read_csv(TRAIN_FILE).dropna(subset=['Smiles', 'pIC50 Value']).reset_index(drop=True)
    y = df['pIC50 Value'].to_numpy(dtype=float)
    # Same positions as step 04: raw SMILES, no standardization, and the split taken on the row order of TRAIN_FILE
    X = morgan_fingerprints(df['Smiles'].tolist()).astype(float)
    dev_idx, test_idx = holdout_split(len(y), test_size=TEST_SIZE, seed=RANDOM_STATE,
                                      groups=fingerprint_groups(df['Smiles'].tolist()))
    X_test = X[test_idx][:, mask] if mask is not None else X[test_idx]
    residuals = y[test_idx] - np.asarray(model.predict(X_test), dtype=float).ravel()
    return {"dev_idx": dev_idx, "test_idx": test_idx, "X": X, "residuals": residuals}


def error_by_domain(model, mask, k=AD_K, z=AD_Z):
    """Error of the deployed model on the hold-out, split by whether the compound falls inside its domain.

    The third OECD principle asks a model to state the domain it is valid in; the paper defines one and uses it to
    bound the screening, but never measured the error on either side of it. The hold-out of step 04 supplies that
    measurement with no new fitting. The domain is fitted on the development partition rather than on the whole
    training file, because that is the data the deployed ensemble saw: fitting it on all of them would put every
    held-out compound in its own reference set and return a similarity of one.

    Returns:
        Dict with the threshold, and the count and mean absolute error of the compounds on each side of it.
    """
    h = holdout_predictions(model, mask)
    domain = fit_similarity_domain(h["X"][h["dev_idx"]], k=k, z=z)
    inside = in_similarity_domain(domain, h["X"][h["test_idx"]])
    error = np.abs(h["residuals"])
    return {"threshold": float(domain["min_similarity"]), "n_in": int(inside.sum()), "n_out": int((~inside).sum()),
            "mae_in": float(error[inside].mean()), "mae_out": float(error[~inside].mean())}


def domain_sensitivity(X_train, X_library, rules=AD_SENSITIVITY_RULES):
    """How many library compounds each applicability-domain rule admits.

    The count of compounds inside the domain depends on a threshold that the literature does not fix (Sahigara et al.,
    2012; Heberger, 2023), so every rule the module implements is reported instead of only the one used.

    Args:
        X_train: (n, d) fingerprints of the training compounds, which define the thresholds.
        X_library: (m, d) fingerprints of the screened compounds.
        rules: iterable of (label, strategy, z, percentile) as in AD_SENSITIVITY_RULES; z and percentile may be None
            for the strategies that do not take them.

    Returns:
        DataFrame with one row per rule: rule, min_similarity, n_inside and percent_inside.
    """
    rows = []
    for label, strategy, z, percentile in rules:
        kwargs = {"strategy": strategy}
        if z is not None:
            kwargs["z"] = z
        if percentile is not None:
            kwargs["percentile"] = percentile
        fitted = fit_similarity_domain(X_train, k=AD_K, **kwargs)
        inside = in_similarity_domain(fitted, X_library)
        rows.append(dict(rule=label, min_similarity=round(fitted['min_similarity'], 4),
                         n_inside=int(inside.sum()), percent_inside=round(100 * float(inside.mean()), 2)))
    return pd.DataFrame(rows)


def find_control(df_res, drug):
    """Exact (case-insensitive) name match first, so that 'Trimethoprim' is not resolved to a combination product."""
    exact = df_res[df_res['Name'].str.lower() == drug.lower()]
    return exact if not exact.empty else df_res[df_res['Name'].str.contains(drug, case=False, na=False)]


# =========================================================
# MAIN PIPELINE
# =========================================================
def run():
    # 1. Initialize the agnostic logger
    setup_logger(LOG_FILE)

    start_pipeline = time.time()
    print("=" * 100)
    print("VIRTUAL SCREENING PIPELINE — TgDHFR Inhibitor Search")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    explain("What this step does", """
        Uses the trained model from step 04 to predict how strongly each FDA-approved drug would inhibit the parasite enzyme
        TgDHFR (Toxoplasma gondii dihydrofolate reductase), without doing any lab work (virtual screening).

        1) Load the model. 2) Measure how similar each drug is to the training molecules (Applicability Domain: the model is
        only trustworthy for molecules similar to those it was trained on); drugs far from them are still scored, but flagged.
        3) Drop drugs that are very large (MW above the limit) or contain atoms outside the allowed set (H, C, N, O, F, P, S,
        Cl, Br, I). 4) Predict pIC50. 5) Report and export the ranking with each drug's similarity to the training set.

        pIC50 = -log10(IC50 in molar). Higher means more potent: 6 is IC50 = 1 uM, 7 is 100 nM, 8 is 10 nM.
        Candidates are later confirmed by docking (step 07) and filtered for drug-likeness/safety (step 08).
    """)

    # ── ML Architecture Loading ──────────────────────────────────────────────
    print(f"\n[1/5] ML ARCHITECTURE LOADING")
    print(f"  [-] Model path: {MODEL_FILE}")
    if not os.path.exists(MODEL_FILE):
        print(f"  [ERROR] {MODEL_FILE} not found. Interrupting execution.")
        sys.exit(1)

    t0 = time.time()
    model = joblib.load(MODEL_FILE)
    print(f"  [+] Ensembled model loaded successfully ({time.time() - t0:.2f}s)")

    mask = None
    if os.path.exists(MASK_FILE):
        mask = np.load(MASK_FILE)
        n_selected = mask.sum()
        total_feats = len(mask)
        print(f"  [-] Mask path: {MASK_FILE}")
        print(
            f"  [+] Mask applied: {n_selected} / {total_feats} features ({(n_selected / total_feats) * 100:.2f}% retention)")
    else:
        print("  [!] No mask detected. Using full 2D Morgan topology (2048 dimensions).")

    # ── Applicability Domain Configuration ────────────────────────────────────
    print(f"\n[2/5] APPLICABILITY DOMAIN CONFIGURATION (SIMILARITY TO THE TRAINING SET)")
    print(f"  [-] Training source: {TRAIN_FILE}")
    t0 = time.time()

    df_train = pd.read_csv(TRAIN_FILE).dropna(subset=['Smiles', 'pIC50 Value'])
    # The compound modelled is the neutral largest fragment: counter-ions and solvents carry fingerprint bits, mass and
    # atoms that are not the ligand's (half of the FDA library is a salt or a mixture), and a salt's charged form would
    # otherwise get a different fingerprint from the free compound
    train_mols = [standardize_ligand(s) for s in df_train['Smiles']]
    train_canonical = {Chem.MolToSmiles(m) for m in train_mols if m is not None}
    X_train_full = morgan_fingerprints(train_mols).astype(np.float32)

    # Similarity is computed on the full 2048-bit fingerprints (Sheridan et al.: all the descriptors)
    domain = fit_similarity_domain(X_train_full, k=AD_K, z=AD_Z)
    train_similarity = nearest_similarity(X_train_full, X_train_full, AD_K, exclude_self=True)

    print(f"  [+] Training fingerprints generated: {X_train_full.shape}")
    print(f"  [+] Similarity domain fitted (k={AD_K}, z={AD_Z}) in {time.time() - t0:.2f}s: minimum mean similarity to the "
          f"{AD_K} nearest training molecules = {domain['min_similarity']:.3f} "
          f"(training molecules, one against the others: median {np.median(train_similarity):.3f})")
    explain("Applicability Domain", f"""
        Prediction error grows as a molecule becomes less similar to the training set (Sheridan et al., 2004). Each FDA drug
        is given its mean Tanimoto similarity to its {AD_K} most similar training molecules. A drug is flagged as inside the
        domain when that value is at least {domain['min_similarity']:.3f}, which is 1 - (mean + {AD_Z} standard deviations) of the
        same distance measured for the {len(df_train)} training molecules against each other (Sahigara et al., 2012). The
        multiplier is arbitrary: the literature gives no rule for it. No drug is excluded on this flag; it is reported with
        every candidate, because predictions outside the domain are extrapolations.
    """)

    # ── FDA Library Ingestion and Structural Filtering ────────────────────────
    print(f"\n[3/5] FDA LIBRARY PROCESSING")
    print(f"  [-] Screening source: {FDA_FILE}")
    if not os.path.exists(FDA_FILE):
        print(f"  [ERROR] {FDA_FILE} not found.")
        sys.exit(1)

    df_fda = pd.read_csv(FDA_FILE)
    df_fda.columns = df_fda.columns.str.strip()
    initial_fda_count = len(df_fda)
    print(f"  [+] Raw compounds imported: {initial_fda_count}")

    t0 = time.time()
    candidates = []
    for _, row in df_fda.iterrows():
        smi = row.get('isosmiles') or row.get('canonicalsmiles')
        if pd.isna(smi): continue

        mol = standardize_ligand(str(smi))
        if mol is None: continue

        mw = Descriptors.MolWt(mol)  # of the ligand, not of the PubChem record with its counter-ions

        if mw > MAX_MW or not contains_only_elements(mol, ALLOWED_ATOMS):
            continue

        fp = morgan_fingerprints([mol])[0].astype(np.float32)
        candidates.append({
            'CID': row.get('cid'), 'Name': row.get('cmpdname'),
            'SMILES': str(smi), 'Ligand_SMILES': Chem.MolToSmiles(mol), 'FP': fp,
        })

    structural_retention = (len(candidates) / initial_fda_count) * 100
    print(
        f"  [+] Physical/Structural Filtering (MW < {MAX_MW}, Allowed Atoms): {len(candidates)} candidates retained ({structural_retention:.1f}%)")

    # ── In-Domain Filtering ───────────────────────────────────────────────────
    X_fda_full = np.array([c['FP'] for c in candidates])
    fda_similarity = similarity_to_domain(domain, X_fda_full)
    inside = in_similarity_domain(domain, X_fda_full)
    final = candidates
    X_final = X_fda_full[:, mask] if mask is not None else X_fda_full

    print(f"  [+] Similarity to the training set of the {len(candidates)} candidates: median {np.median(fda_similarity):.3f} "
          f"(5th-95th percentile {np.percentile(fda_similarity, 5):.3f}-{np.percentile(fda_similarity, 95):.3f})")
    print(f"  [+] Inside the applicability domain: {int(inside.sum())} compounds ({100 * inside.mean():.1f}%); "
          f"all are scored, none is excluded")
    print(f"  [+] Total filtering time: {time.time() - t0:.2f}s")

    sensitivity = domain_sensitivity(X_train_full, X_fda_full)
    os.makedirs(os.path.dirname(AD_SENSITIVITY_CSV), exist_ok=True)
    sensitivity.to_csv(AD_SENSITIVITY_CSV, index=False)
    print(f"  [+] Threshold sensitivity ({len(sensitivity)} rules) saved to {AD_SENSITIVITY_CSV}:")
    for _, r in sensitivity.iterrows():
        print(f"      {r['rule']:<18} similarity >= {r['min_similarity']:.3f} -> {r['n_inside']:>5} compounds "
              f"({r['percent_inside']:.1f}%)")
    explain("Reading the filter counts", f"""
        {initial_fda_count} drugs in the library -> {len(candidates)} after size/atom filters, all scored -> {int(inside.sum())}
        of them inside the model's domain. Drugs lost at the first stage were never scored. A low share inside the domain
        means the FDA library is chemically far from the training set: the predictions are then extrapolations and are
        less reliable, however high they rank.
    """)

    # ── ML Inference ──────────────────────────────────────────────────────────
    print(f"\n[4/5] ML INFERENCE - BIOACTIVITY PREDICTION (pIC50)")
    t0 = time.time()
    preds = model.predict(X_final)
    if preds.ndim > 1:
        preds = preds.flatten()

    print(f"  [+] Inferences completed in {time.time() - t0:.3f}s")
    print(f"  [-] Prediction Statistics -> Mean: {preds.mean():.4f} | Max: {preds.max():.4f} | Min: {preds.min():.4f}")

    t0 = time.time()
    conformal = calibrate_conformal(model, mask)
    print(f"  [+] Conformal calibration on the {conformal['n_calibration']}-compound hold-out of step 04 in "
          f"{time.time() - t0:.2f}s: +/-{conformal['half_width']:.2f} log units at {conformal['coverage']:.0f}% "
          f"coverage (mean absolute residual {conformal['mae']:.2f})")
    t0 = time.time()
    ad_error = error_by_domain(model, mask)
    print(f"  [+] Hold-out error inside vs outside the domain in {time.time() - t0:.2f}s "
          f"(threshold {ad_error['threshold']:.3f} fitted on the development partition): "
          f"MAE {ad_error['mae_in']:.3f} on the {ad_error['n_in']} inside, "
          f"{ad_error['mae_out']:.3f} on the {ad_error['n_out']} outside")
    explain("Reading the interval", f"""
        Every predicted potency is reported as pIC50 +/- {conformal['half_width']:.2f}. The interval comes from the absolute
        errors this same model made on the {conformal['n_calibration']} compounds held out in step 04, and covers the true value
        of a new compound {conformal['coverage']:.0f}% of the time provided that compound resembles the held-out ones. For a drug
        outside the applicability domain the coverage is not guaranteed, and the interval should be read as a lower bound on the
        uncertainty, not as its measure.
    """)

    # Result dataframe construction
    rows = []
    for i, c in enumerate(final):
        metrics = ligand_efficiency_metrics(preds[i], c['Ligand_SMILES'], decimals=2)
        rows.append({
            'CID': c['CID'], 'Name': c['Name'], 'SMILES': c['SMILES'], 'Ligand_SMILES': c['Ligand_SMILES'],
            'pIC50_pred': round(float(preds[i]), 4),
            'pIC50_lower': round(float(preds[i]) - conformal['half_width'], 4),
            'pIC50_upper': round(float(preds[i]) + conformal['half_width'], 4),
            **metrics,
            'AD_similarity': round(float(fda_similarity[i]), 4),
            'In_AD': bool(inside[i]),
            # Both sides are the canonical SMILES of the standardized ligand, so membership is an exact comparison
            'In_train': c['Ligand_SMILES'] in train_canonical,
        })
    df_res = pd.DataFrame(rows).sort_values('pIC50_pred', ascending=False).reset_index(drop=True)

    # ── Reports and Export ────────────────────────────────────────────────────
    print(f"\n[5/5] PERFORMANCE REPORTS AND EXPORT")
    explain("Report A: sanity check against known drugs", """
        Pyrimethamine and trimethoprim are classic DHFR inhibitors with known experimental pIC50. If the model predicts them
        close to the lab value it is behaving sensibly. Status: absolute error < 0.5 = EXCELLENT, < 1.0 = ACCEPTABLE, else ALERT.
        Caution: if these drugs (or close analogues) are in the training set, a good match is partly memorisation and not a
        true test of generalisation.
    """)
    print("\n" + "-" * 80)
    print("REPORT A: Internal Validation vs Known TgDHFR Controls")
    print("-" * 80)
    print(f"{'Drug':<18} | {'pIC50 Exp.':>12} | {'pIC50 Pred.':>12} | {'Abs Error':>10} | {'Status'}")
    print("-" * 80)
    for drug, real in KNOWN_VALUES.items():
        match = find_control(df_res, drug)
        if not match.empty:
            pred = match.iloc[0]['pIC50_pred']
            err = abs(real - pred)
            status = "EXCELLENT" if err < 0.5 else "ACCEPTABLE" if err < 1.0 else "ALERT"
            print(f"{drug:<18} | {real:>12.2f} | {pred:>12.4f} | {err:>10.4f} | {status}")
        else:
            print(f"{drug:<18} | [Excluded in previous filters]")

    explain("Report B: ranking and efficiency metrics", """
        Besides predicted potency (pIC50), the table gives metrics that judge whether the potency is 'earned' efficiently:
        LE (ligand efficiency) = potency per heavy atom, >= 0.3 is generally considered good; BEI = potency per kDa of mass;
        LLE = pIC50 minus logP, >= 5 suggests potency is not just coming from greasiness (lipophilicity); SEI = potency per
        polar surface area. A high pIC50 with poor LE/LLE usually means a big or greasy molecule that is a weaker lead.
    """)
    # One row per ligand: the same compound listed as a free base and as several salts is ranked once. The surviving row
    # carries the shortest name, except that a PubChem entry without a title ("CID 336805") never wins over a named one.
    _names = df_res['Name'].astype(str)
    unique_ligands = (df_res.assign(_untitled=_names.str.fullmatch(r"CID \d+"), _name_length=_names.str.len())
                      .sort_values(['pIC50_pred', '_untitled', '_name_length'], ascending=[False, True, True])
                      .drop_duplicates('Ligand_SMILES').drop(columns=['_untitled', '_name_length']))

    print("\n" + "-" * 100)
    print("REPORT B: Top 10 FDA Candidates (One Row per Ligand, Sorted by Predicted Affinity)")
    print("-" * 100)
    print(f"{'Rank':<5} {'Compound Name':<30} {'pIC50':>7} {'LE':>6} {'BEI':>7} {'LLE':>6} {'SEI':>6}")
    print("-" * 100)
    for rank, (_, r) in enumerate(unique_ligands.head(10).iterrows(), 1):
        name = str(r['Name'])[:28]
        print(f"{rank:<5} {name:<30} {r['pIC50_pred']:>7.4f} {r['LE']:>6.2f} "
              f"{r['BEI']:>7.2f} {r['LLE']:>6.2f} {r['SEI']:>6.2f}")

    # Safe export
    paper_top_mask = df_res['Name'].str.contains('|'.join(PAPER_TOP), case=False, na=False)

    top10 = unique_ligands.head(10).copy()
    top10['Type'] = '[TOP_ML]'

    refs = df_res[paper_top_mask & ~df_res['Ligand_SMILES'].isin(top10['Ligand_SMILES'])].copy()  # not twice
    refs['Type'] = '[REFERENCE]'

    combined = pd.concat([top10, refs]).drop_duplicates('CID').sort_values('pIC50_pred', ascending=False)

    # Write to agnostic CSV
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    combined.to_csv(OUTPUT_CSV, index=False)

    os.makedirs(os.path.dirname(LATEX_SCREENING), exist_ok=True)
    values = {"ScreenNLibrary": initial_fda_count, "ScreenNStructural": len(candidates), "ScreenNDomain": int(inside.sum()),
              "ScreenNCandidates": len(combined), "ScreenNTopML": int((combined['Type'] == '[TOP_ML]').sum()),
              "ScreenNReference": int((combined['Type'] == '[REFERENCE]').sum()),
              "ScreenNTrainMols": len(df_train), "ScreenMaskBits": int(mask.sum()) if mask is not None else 2048,
              "ScreenMaxMW": f"{MAX_MW:.0f}", "ScreenADNeighbors": AD_K, "ScreenADZ": f"{AD_Z}",
              "ScreenADMinSimilarity": f"{domain['min_similarity']:.3f}",
              "ScreenConformalHalfWidth": f"{conformal['half_width']:.2f}",
              "ScreenConformalCoverage": f"{conformal['coverage']:.0f}",
              "ScreenConformalNCal": conformal['n_calibration'],
              "ScreenADHoldoutThreshold": f"{ad_error['threshold']:.3f}",
              "ScreenADHoldoutNIn": ad_error['n_in'], "ScreenADHoldoutNOut": ad_error['n_out'],
              "ScreenADHoldoutMaeIn": f"{ad_error['mae_in']:.3f}",
              "ScreenADHoldoutMaeOut": f"{ad_error['mae_out']:.3f}",
              "ScreenADSensitivityMin": int(sensitivity['n_inside'].min()),
              "ScreenADSensitivityMax": int(sensitivity['n_inside'].max()),
              "ScreenADTrainMedian": f"{np.median(train_similarity):.2f}",
              "ScreenADFdaMedian": f"{np.median(fda_similarity):.2f}",
              "ScreenADFdaLow": f"{np.percentile(fda_similarity, 5):.2f}",
              "ScreenADFdaHigh": f"{np.percentile(fda_similarity, 95):.2f}",
              "ScreenADFdaMax": f"{fda_similarity.max():.2f}",
              "ScreenNCandidatesInDomain": int(combined['In_AD'].sum()),
              "ScreenNCandidatesInTrain": int(combined['In_train'].sum()),
              "ScreenNCandidatesInDomainNovel": int((combined['In_AD'] & ~combined['In_train']).sum()),
              "ScreenADCandidatesMedian": f"{combined['AD_similarity'].median():.2f}",
              "ScreenTrainMaxMW": f"{max(Descriptors.MolWt(m) for m in train_mols):.0f}",
              "ScreenTrainNOutsideElements": sum(1 for m in train_mols if not contains_only_elements(m, ALLOWED_ATOMS))}
    for cand in ("Methotrexate", "Trimetrexate", "Pralatrexate", "Triamterene", "Pyrimethamine"):
        row = find_control(df_res, cand)
        if not row.empty:
            r0 = row.iloc[0]
            values[f"Cand{cand}Pred"] = f"{r0['pIC50_pred']:.2f}"
            values[f"Cand{cand}LE"] = f"{r0['LE']:.2f}"
            values[f"Cand{cand}BEI"] = f"{r0['BEI']:.1f}"
            values[f"Cand{cand}Sim"] = f"{r0['AD_similarity']:.2f}"
            values[f"Cand{cand}Lower"] = f"{r0['pIC50_lower']:.2f}"
            values[f"Cand{cand}Upper"] = f"{r0['pIC50_upper']:.2f}"
    antifolate_le = [find_control(df_res, n).iloc[0]['LE'] for n in ("Methotrexate", "Trimetrexate", "Pralatrexate")
                     if not find_control(df_res, n).empty]
    values["AntifolateLEMin"], values["AntifolateLEMax"] = f"{min(antifolate_le):.2f}", f"{max(antifolate_le):.2f}"
    for drug, real in KNOWN_VALUES.items():
        match = find_control(df_res, drug)
        if not match.empty:
            pred = match.iloc[0]['pIC50_pred']
            values[f"Control{drug}Exp"] = f"{real:.2f}"
            values[f"Control{drug}Pred"] = f"{pred:.2f}"
            values[f"Control{drug}Err"] = f"{abs(real - pred):.2f}"
    os.makedirs(os.path.dirname(LATEX_SCREENING), exist_ok=True)
    with open(LATEX_SCREENING, "w", encoding="utf-8") as f:
        f.write(format_macros(values, header="Auto-generated by 05_virtual_screening.py"))

    print("\n" + "=" * 100)
    print(f"[SUCCESS] {len(combined)} candidates safely exported to:")
    print(f"        -> {OUTPUT_CSV}")
    print(f"        Logs saved in: {LOG_FILE}")
    print(f"        Total execution time: {time.time() - start_pipeline:.2f}s")
    print("=" * 100)


if __name__ == "__main__":
    run()