"""
Step 19: stronger neural baselines on the 25 shared outer folds.

The D-MPNN of steps 09/12 is a single network trained from scratch. Four variants test whether a stronger neural model
closes the gap to the classical ensembles:
  dmpnn_ens5   the default D-MPNN averaged over 5 seeds (removes the seed-to-seed variance of one network)
  dmpnn_rdkit  the default D-MPNN with the 217 RDKit 2D descriptors appended to the learned molecular vector
  chemeleon    message passing initialized from the CheMeleon foundation model (pretrained on PubChem descriptors), then
               fine-tuned with the same 100-epoch schedule
  mlp_ecfp     a multilayer perceptron on the 2048-bit Morgan fingerprints (a neural model without learned representation)
Every variant is fitted on the outer training part only, with no tuning, and results are checkpointed per fold.
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from paths_config import *
from logger_utils import setup_logger, explain
from qsartools.splits import outer_splits
from qsartools.featurization import morgan_fingerprints, rdkit_2d_descriptors
from qsartools.parallel import SAFE_CPU_ENV, run_tasks
from qsartools.latex import newcommand
from qsartools import latex

GNN_PAIRWISE_COLS = "l" + latex.RAGGED_X + "rcccc"

STRONG_PAIRWISE_COLS = "l" + latex.RAGGED_X + "rcccc"

TUNED_CONFIG_COLS = "r" + latex.RAGGED_X + "cccc"

STRONG_COLS = latex.RAGGED_X + "cccrcc"

CHECKPOINT_19 = os.path.join(RESULTS_DIR, "19_gnn_strong_checkpoint.csv")
OOF_19 = os.path.join(RESULTS_DIR, "19_gnn_strong_oof_predictions.csv")
TESTS_19 = os.path.join(RESULTS_DIR, "19_gnn_strong_vs_classical_tests.csv")
LATEX_GNN_STRONG = os.path.join(LATEX_DIR, "gnn_strong_variables.tex")
CHEMELEON_FILE = os.path.join(os.path.expanduser("~"), ".chemprop", "chemeleon_mp.pt")

VARIANTS = [v for v in os.environ.get("MLGNN_K19_VARIANTS", "mlp_ecfp,dmpnn_ens5,dmpnn_rdkit,chemeleon").split(",") if v]
VARIANT_LABEL = {"dmpnn_ens5": "DmpnnEns", "dmpnn_rdkit": "DmpnnRdkit", "chemeleon": "Chemeleon", "mlp_ecfp": "MlpEcfp"}
# Relative cost of one fold, used to start the longest tasks first
VARIANT_COST = {"chemeleon": 10, "dmpnn_ens5": 5, "dmpnn_rdkit": 1, "mlp_ecfp": 0.1}
N_ENSEMBLE = 5
EPOCHS = int(os.environ.get("MLGNN_GNN_EPOCHS", "100"))
THREADS_PER_WORKER = int(os.environ.get("MLGNN_K19_THREADS", "4"))


def train_predict_mpnn(smiles_tr, y_tr, smiles_te, seed, threads, x_d_tr=None, x_d_te=None, foundation=None):
    """One Chemprop MPNN with the default settings of step 09 (hidden size 300, depth 3, mean aggregation, batch norm,
    100 epochs, standardized targets). x_d_*: extra molecule descriptors, already imputed and scaled with the training
    statistics, concatenated to the learned vector before the feed-forward network. foundation: path of a CheMeleon
    checkpoint whose message passing initializes the network (it then requires the v2 atom featurizer)."""
    import torch
    from lightning import pytorch as pl
    from chemprop import data as cpdata, featurizers, models, nn as cpnn
    torch.set_num_threads(threads)
    pl.seed_everything(seed, workers=True)
    if foundation:
        featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(atom_featurizer=featurizers.MultiHotAtomFeaturizer.v2())
        ckpt = torch.load(foundation, weights_only=True)
        mp_block = cpnn.BondMessagePassing(**ckpt["hyper_parameters"])
        mp_block.load_state_dict(ckpt["state_dict"])
    else:
        featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        mp_block = cpnn.BondMessagePassing()

    def dataset(smiles, ys, x_d):
        points = [cpdata.MoleculeDatapoint.from_smi(s, [t], x_d=None if x_d is None else x_d[i])
                  for i, (s, t) in enumerate(zip(smiles, ys))]
        return cpdata.MoleculeDataset(points, featurizer)

    train_dset = dataset(smiles_tr, y_tr, x_d_tr)
    test_dset = dataset(smiles_te, np.zeros(len(smiles_te)), x_d_te)
    scaler = train_dset.normalize_targets()
    test_dset.normalize_targets(scaler)
    n_extra = 0 if x_d_tr is None else x_d_tr.shape[1]
    ffn = cpnn.RegressionFFN(input_dim=mp_block.output_dim + n_extra)
    mpnn = models.MPNN(mp_block, cpnn.MeanAggregation(), ffn, batch_norm=True, metrics=[cpnn.metrics.RMSE()])
    trainer = pl.Trainer(max_epochs=EPOCHS, enable_progress_bar=False, enable_model_summary=False,
                         enable_checkpointing=False, logger=False, accelerator="cpu")
    trainer.fit(mpnn, cpdata.build_dataloader(train_dset, shuffle=True, num_workers=0))
    preds = trainer.predict(mpnn, cpdata.build_dataloader(test_dset, shuffle=False, num_workers=0))
    return scaler.inverse_transform(torch.cat(preds).numpy().reshape(-1, 1)).flatten()


def scaled_descriptors(X_tr, X_te):
    """Median imputation and standardization fitted on the training part; constant columns are dropped."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp = SimpleImputer(strategy="median").fit(X_tr)
    A, B = imp.transform(X_tr), imp.transform(X_te)
    keep = A.std(axis=0) > 0
    sc = StandardScaler().fit(A[:, keep])
    return sc.transform(A[:, keep]).astype(np.float32), np.clip(sc.transform(B[:, keep]), -10, 10).astype(np.float32)


def run_task(task):
    from sklearn.metrics import mean_absolute_error, r2_score
    variant, fold, tr, te, smiles, y, threads = task
    t0 = time.time()
    seed = RANDOM_STATE + fold
    s_tr, s_te = [smiles[i] for i in tr], [smiles[i] for i in te]
    if variant == "dmpnn_ens5":
        pred = np.mean([train_predict_mpnn(s_tr, y[tr], s_te, seed + 1000 * k, threads) for k in range(N_ENSEMBLE)], axis=0)
    elif variant == "dmpnn_rdkit":
        X = rdkit_2d_descriptors(smiles)
        x_tr, x_te = scaled_descriptors(X[tr], X[te])
        pred = train_predict_mpnn(s_tr, y[tr], s_te, seed, threads, x_tr, x_te)
    elif variant == "chemeleon":
        pred = train_predict_mpnn(s_tr, y[tr], s_te, seed, threads, foundation=CHEMELEON_FILE)
    elif variant == "mlp_ecfp":
        from sklearn.neural_network import MLPRegressor
        X = morgan_fingerprints(smiles).astype(np.float32)
        mlp = MLPRegressor(hidden_layer_sizes=(512, 128), alpha=1e-3, early_stopping=True, validation_fraction=0.1,
                           max_iter=500, random_state=seed)
        pred = mlp.fit(X[tr], y[tr]).predict(X[te])
    else:
        raise ValueError(f"Unknown variant '{variant}'")
    r2, mae = float(r2_score(y[te], pred)), float(mean_absolute_error(y[te], pred))
    print(f"  {variant:<12} fold {fold:>2} R2={r2:.4f} MAE={mae:.4f} ({time.time() - t0:.0f}s)", flush=True)
    # Cores: this fold trained inside one worker with that many threads, so Time_s is wall-clock on `threads` cores
    # and only Time_s x Cores can be compared with a classical fold, whose inner search used far more (step 01)
    return (dict(variant=variant, Fold=fold, R2=r2, MAE=mae, N_train=len(tr), N_test=len(te), Time_s=time.time() - t0,
                 Cores=threads),
            pd.DataFrame(dict(variant=variant, Fold=fold, row=te, y_true=y[te], y_pred=pred)))


MODE_DISPLAY = {"morgan": "Morgan", "rdkit2d": "RDKit 2D", "rdkit2d_fp": "RDKit 2D+FP",
                "rdkit2d3d_fp": "RDKit 2D+3D+FP"}
METRIC_DISPLAY = {"RTwo": "$R^2$", "Mae": "MAE", "MAE": "MAE"}


def fmt_p(value):
    """A p below the fourth decimal prints as a bound, not as 0.0000."""
    return "$<$0.0001" if value < 1e-4 else f"{value:.4f}"


def write_strong_pairwise_table(comparisons):
    """Each neural variant of this step against each classical representation, in both metrics."""
    lines = ["% Auto-generated by 19_gnn_strong_baselines.py",
             latex.tabular_open(GNN_PAIRWISE_COLS), "\\toprule",
             "\\textbf{Metric} & \\textbf{Comparison} & \\textbf{Difference} & \\textbf{90\\% CI} & "
             "$p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & $p_{\\mathrm{equiv}}$ \\\\", "\\midrule"]
    for metric in ("RTwo", "Mae"):
        for _, r in comparisons[comparisons["Metric"] == metric].iterrows():
            display = VARIANT_DISPLAY.get(
                next((v for v, lab in VARIANT_LABEL.items() if lab == r["model"]), ""), r["model"])
            lines.append(f"{METRIC_DISPLAY[metric]} & {display} vs {MODE_DISPLAY[r['Classical']]} & "
                         f"${r['mean_diff_model_minus_classical']:+.3f}$ & "
                         f"[${r['ci90_low']:+.3f}$, ${r['ci90_high']:+.3f}$] & {fmt_p(r['p_raw'])} & "
                         f"{fmt_p(r['p_holm'])} & {fmt_p(r['p_equiv'])} \\\\")
        if metric == "RTwo":
            lines.append("\\midrule")
    lines += ["\\bottomrule", latex.tabular_close(GNN_PAIRWISE_COLS)]
    with open(LATEX_STRONG_PAIRWISE_TABLE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[EXPORT] Strong pairwise table saved to {LATEX_STRONG_PAIRWISE_TABLE}", flush=True)


VARIANT_DISPLAY = {
    "mlp_ecfp": "MLP on ECFP4",
    "dmpnn_rdkit": "D-MPNN with RDKit 2D descriptors",
    "dmpnn_ens5": f"Ensemble of {N_ENSEMBLE} D-MPNN",
    "chemeleon": "D-MPNN initialized from CheMeleon",
}


def write_gnn_pairwise_table():
    """The two D-MPNN variants of the main benchmark against each classical representation, in both metrics. These
    are the comparisons the manuscript quotes inline; the table gives all of them with their intervals so that the
    quoted figures can be located."""
    sources = [("D-MPNN, default", GNN_VS_CLASSICAL_CSV),
               ("D-MPNN, tuned", GNN_TUNED_VS_CLASSICAL_CSV)]
    frames = []
    for display, path in sources:
        if not os.path.exists(path):
            print(f"  [WARNING] {path} not found; skipped in the D-MPNN pairwise table.")
            continue
        df = pd.read_csv(path)
        df["display"] = display
        frames.append(df)
    if not frames:
        return
    comparisons = pd.concat(frames, ignore_index=True)
    lines = ["% Auto-generated by 19_gnn_strong_baselines.py",
             latex.tabular_open(STRONG_PAIRWISE_COLS), "\\toprule",
             "\\textbf{Metric} & \\textbf{Comparison} & \\textbf{Difference} & \\textbf{90\\% CI} & "
             "$p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & $p_{\\mathrm{equiv}}$ \\\\", "\\midrule"]
    for metric in ("RTwo", "Mae"):
        for _, r in comparisons[comparisons["Metric"] == metric].iterrows():
            lines.append(f"{METRIC_DISPLAY[metric]} & {r['display']} vs {MODE_DISPLAY[r['Classical']]} & "
                         f"${r['mean_diff_model_minus_classical']:+.3f}$ & "
                         f"[${r['ci90_low']:+.3f}$, ${r['ci90_high']:+.3f}$] & {fmt_p(r['p_raw'])} & "
                         f"{fmt_p(r['p_holm'])} & {fmt_p(r['p_equiv'])} \\\\")
        if metric == "RTwo":
            lines.append("\\midrule")
    lines += ["\\bottomrule", latex.tabular_close(STRONG_PAIRWISE_COLS)]
    with open(LATEX_GNN_PAIRWISE_TABLE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[EXPORT] D-MPNN pairwise table saved to {LATEX_GNN_PAIRWISE_TABLE}", flush=True)


def write_gnn_tuned_config_table():
    """The configuration the nested search picked in every outer fold, the counterpart for the network of the table
    of stacking compositions chosen for the classical ensembles."""
    if not os.path.exists(GNN_TUNED_CHECKPOINT):
        print(f"  [WARNING] {GNN_TUNED_CHECKPOINT} not found; skipped in the tuned configuration table.")
        return
    df = pd.read_csv(GNN_TUNED_CHECKPOINT).sort_values("Fold")
    lines = ["% Auto-generated by 19_gnn_strong_baselines.py",
             latex.tabular_open(TUNED_CONFIG_COLS), "\\toprule",
             "\\textbf{Fold} & \\textbf{Configuration selected} & \\textbf{Inner RMSE} & "
             "\\textbf{Inner RMSE, default} & $R^2$ & \\textbf{MAE} \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cfg = str(r["Best_Config"]).replace("h", "hidden ").replace("_d", ", depth ").replace("_p", ", dropout ")
        lines.append(f"{int(r['Fold'])} & {cfg} & {r['Inner_RMSE_Best']:.3f} & {r['Inner_RMSE_Default']:.3f} & "
                     f"{r['R2']:.3f} & {r['MAE']:.3f} \\\\")
    lines += ["\\bottomrule", latex.tabular_close(TUNED_CONFIG_COLS)]
    with open(LATEX_GNN_TUNED_CONFIG_TABLE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[EXPORT] Tuned configuration table saved to {LATEX_GNN_TUNED_CONFIG_TABLE}", flush=True)


def write_strong_table(summary, comparisons, morgan, gnn_default, gnn_fold_minutes):
    """Every neural variant of this step against the Morgan ensemble on the shared outer folds, with the Morgan
    ensemble and the default D-MPNN as reference rows. p is Holm-adjusted within the four classical representations;
    p_equiv is the TOST against the margin used throughout the study."""
    vs_morgan = {r["model"]: r for r in comparisons.to_dict("records")
                 if r["Classical"] == "morgan" and r["Metric"] == "RTwo"}
    lines = ["% Auto-generated by 19_gnn_strong_baselines.py",
             latex.tabular_open(STRONG_COLS), "\\toprule",
             "\\textbf{Model} & $R^2$ & MAE & \\textbf{min/fold} & $\\Delta R^2$ & $p$ & $p_{\\mathrm{equiv}}$ \\\\",
             "\\midrule",
             f"Morgan ensemble (reference) & ${morgan['R2_outer'].mean():.3f} \\pm "
             f"{morgan['R2_outer'].std(ddof=1):.3f}$ & {morgan['MAE_outer'].mean():.3f} & "
             f"{morgan['Time_s'].mean() / 60:.1f} & --- & --- & --- \\\\",
             f"D-MPNN, default & ${gnn_default['R2'].mean():.3f} \\pm {gnn_default['R2'].std(ddof=1):.3f}$ & "
             f"{gnn_default['MAE'].mean():.3f} & {gnn_fold_minutes:.1f} & --- & --- & --- \\\\",
             "\\midrule"]
    for variant in sorted(summary, key=lambda v: -summary[v]["r2"]):
        label = VARIANT_LABEL[variant]
        if label not in vs_morgan:
            continue
        s, d = summary[variant], vs_morgan[label]
        lines.append(f"{VARIANT_DISPLAY[variant]} & ${s['r2']:.3f} \\pm {s['sd']:.3f}$ & {s['mae']:.3f} & "
                     f"{s['minutes']:.1f} & ${d['mean_diff_model_minus_classical']:+.3f}$ & "
                     f"{d['p_holm']:.3f} & {d['p_equiv']:.3f} \\\\")
    lines += ["\\bottomrule", latex.tabular_close(STRONG_COLS)]
    with open(LATEX_STRONG_TABLE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[EXPORT] Strong-baseline table saved to {LATEX_STRONG_TABLE}", flush=True)


def main():
    setup_logger(os.path.join(LOGS_DIR, "19_gnn_strong_baselines.log"))
    print("=" * 105)
    print("19_gnn_strong_baselines.py — Stronger neural baselines on the shared outer folds")
    print("=" * 105)
    explain("What this step does", """
        The graph network of steps 09 and 12 was trained from scratch, one network per fold. A fair objection is that a
        stronger neural model might have matched the classical ensembles. This step tries four: an average of five graph
        networks, a graph network that also receives the RDKit descriptors, a graph network that starts from CheMeleon (a
        model pretrained on about a million PubChem molecules), and a plain neural network on the Morgan fingerprints. All
        are scored on the same 25 folds as every other model and compared with the same corrected tests.
    """)
    if "chemeleon" in VARIANTS and not os.path.exists(CHEMELEON_FILE):
        print(f"[ERROR] CheMeleon weights not found at {CHEMELEON_FILE} "
              "(download https://zenodo.org/records/15460715/files/chemeleon_mp.pt).")
        sys.exit(1)

    df = pd.read_csv(TRAIN_FILE).dropna(subset=['Smiles', 'pIC50 Value']).reset_index(drop=True)
    smiles, y = df['Smiles'].tolist(), df['pIC50 Value'].to_numpy()
    folds = list(outer_splits(smiles, CFG['OUTER_N_SPLITS'], CFG['OUTER_N_REPEATS'], RANDOM_STATE, SPLIT_KIND))

    done = pd.read_csv(CHECKPOINT_19) if os.path.exists(CHECKPOINT_19) else pd.DataFrame(columns=["variant", "Fold"])
    done_keys = set(zip(done["variant"], done["Fold"]))
    tasks = [(v, f, tr, te, smiles, y, THREADS_PER_WORKER)
             for v in sorted(VARIANTS, key=lambda v: -VARIANT_COST.get(v, 1))
             for f, (tr, te) in enumerate(folds) if (v, f) not in done_keys]
    print(f"  {len(tasks)} variant x fold tasks to run ({len(done_keys)} already in the checkpoint)")

    if tasks:
        # MLGNN_K19_WORKERS caps the pool explicitly, for a driver that runs this step on several data sets at once:
        # one data set of five folds leaves most of the machine idle, and two uncapped processes would oversubscribe it.
        n_workers = int(os.environ.get("MLGNN_K19_WORKERS", "0")) or (os.cpu_count() or 1) // THREADS_PER_WORKER
        n_workers = max(1, min(len(tasks), n_workers))
        print(f"  {n_workers} workers x {THREADS_PER_WORKER} threads")
        # Workers occasionally died with SIGILL on this AVX-only CPU; see qsartools.parallel for the cap and the retries
        os.environ.update(SAFE_CPU_ENV)

        def save(task, result):
            row, pred = result
            pd.DataFrame([row]).to_csv(CHECKPOINT_19, mode="a", header=not os.path.exists(CHECKPOINT_19), index=False)
            pred.to_csv(OOF_19, mode="a", header=not os.path.exists(OOF_19), index=False)

        run_tasks(run_task, tasks, n_workers, on_result=save)

    from nb_stats import compare_to_classical, EQUIVALENCE_MARGIN_R2, EQUIVALENCE_MARGIN_MAE
    from qsartools.stats import corrected_ttest
    scores = pd.read_csv(CHECKPOINT_19)
    checkpoint = pd.read_csv(CHECKPOINT_FILE)
    gnn_default = pd.read_csv(GNN_FOLD_SCORES_CSV).sort_values("Fold").reset_index(drop=True)
    morgan = checkpoint[checkpoint["Mode"] == "morgan"]
    morgan_minutes = morgan["Time_s"].mean() / 60
    # Reported in minutes so that the neural and classical costs share a unit in the text
    values = {"ClassicalMorganFoldMinutes": f"{morgan_minutes:.1f}"}
    # Wall-clock minutes answer "how long did I wait", not "what did it cost": a classical fold spreads its inner
    # search over N_JOBS cores while a neural fold trains on the threads of one worker, so the two wall-clock figures
    # describe different machines. Core-minutes (wall clock x cores) is the comparable unit, and is exported whenever
    # both sides recorded the cores they ran on. Runs from before that column exists export the wall-clock figures only.
    morgan_core_minutes = (morgan["Time_s"] * morgan["Cores"]).mean() / 60 if "Cores" in morgan else None
    if morgan_core_minutes is not None:
        values["ClassicalMorganFoldCoreMinutes"] = f"{morgan_core_minutes:.0f}"
    tables, summary = [], {}
    for variant in VARIANTS:
        s = scores[scores["variant"] == variant].sort_values("Fold").reset_index(drop=True)
        if len(s) != len(folds):
            print(f"  [WARNING] {variant}: {len(s)}/{len(folds)} folds available; not summarized.")
            continue
        label = VARIANT_LABEL[variant]
        s[["Fold", "R2", "MAE", "N_train", "N_test"]].to_csv(os.path.join(RESULTS_DIR, f"19_{variant}_fold_scores.csv"),
                                                             index=False)
        values[f"{label}RTwoMean"], values[f"{label}RTwoStd"] = f"{s['R2'].mean():.3f}", f"{s['R2'].std(ddof=1):.3f}"
        values[f"{label}Mae"], values[f"{label}FoldMinutes"] = f"{s['MAE'].mean():.3f}", f"{s['Time_s'].mean() / 60:.1f}"
        cost_factor = s["Time_s"].mean() / 60 / morgan_minutes

        def as_factor(value):
            return f"{value:.1f}" if value >= 1 else f"{value:.2f}"

        values[f"{label}CostFactor"] = as_factor(cost_factor)  # wall clock, on the cores each run happened to get
        if morgan_core_minutes is not None and "Cores" in s:
            core_minutes = (s["Time_s"] * s["Cores"]).mean() / 60
            values[f"{label}FoldCoreMinutes"] = f"{core_minutes:.0f}"
            values[f"{label}CostFactorCores"] = as_factor(core_minutes / morgan_core_minutes)
        table, macros = compare_to_classical(s, checkpoint, f"{label}Vs")
        values.update(macros)
        tables.append(table.assign(model=label))
        summary[variant] = dict(r2=s["R2"].mean(), sd=s["R2"].std(ddof=1), mae=s["MAE"].mean(),
                                minutes=s["Time_s"].mean() / 60)
        for metric, col, margin in (("RTwo", "R2", EQUIVALENCE_MARGIN_R2), ("Mae", "MAE", EQUIVALENCE_MARGIN_MAE)):
            res = corrected_ttest(s[col].values - gnn_default[col].values, s["N_train"].mean(), s["N_test"].mean(),
                                  margin=margin)
            values[f"{label}VsGnnDefaultDiff{metric}"] = f"{res['mean_diff']:+.3f}"
            values[f"{label}VsGnnDefaultP{metric}"] = f"{res['p']:.3f}"
        print(f"  {variant:<12} R2 = {s['R2'].mean():.4f} ± {s['R2'].std(ddof=1):.4f} | MAE = {s['MAE'].mean():.4f} | "
              f"vs default D-MPNN dR2 = {values[f'{label}VsGnnDefaultDiffRTwo']} (p = {values[f'{label}VsGnnDefaultPRTwo']})")
    if tables:
        comparisons = pd.concat(tables, ignore_index=True)
        comparisons.to_csv(TESTS_19, index=False)
        morgan = checkpoint[checkpoint["Mode"] == "morgan"]
        macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(LATEX_TIMING).read()))
        write_strong_table(summary, comparisons, morgan, gnn_default, float(macros["GnnFoldSecMean"]) / 60)
        write_strong_pairwise_table(comparisons)
    write_gnn_pairwise_table()
    write_gnn_tuned_config_table()
    os.makedirs(os.path.dirname(LATEX_GNN_STRONG), exist_ok=True)
    with open(LATEX_GNN_STRONG, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by 19_gnn_strong_baselines.py\n")
        for name, value in values.items():
            f.write(newcommand(name, value))
    print(f"[EXPORT] {len(values)} LaTeX variables saved to {LATEX_GNN_STRONG}")


if __name__ == "__main__":
    main()
