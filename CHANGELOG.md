# Changelog

What each archived release of this repository contains, so that a reader can tell which state of the code produced
which state of the manuscript. Every release is archived on Zenodo with its own DOI; the concept DOI
[10.5281/zenodo.24083750](https://doi.org/10.5281/zenodo.24083750) always resolves to the latest.

## Versions and what they mean

| Version | State of the work |
| --- | --- |
| `v0.9.x` | milestones before submission: the analysis is complete in parts, the manuscript is not final |
| `v1.0.0` | the version submitted to the journal, and the DOI the manuscript cites |
| `v1.1`, `v1.2`, … | the revisions (R1, R2), one release each, so a reviewer can see exactly what changed |
| `v2.0` | the published version |

A release is created from a tag through the GitHub *Releases* page, which is what triggers the Zenodo archive; the
metadata of the archive comes from [`.zenodo.json`](.zenodo.json) and the citation from
[`CITATION.cff`](CITATION.cff).

## Unreleased — on the way to v1.0.0

The work since v0.9.0 is archived in one release, `v1.0.0`, the version submitted to the journal: its DOI is the one
the manuscript cites, so it is cut when the manuscript is frozen and not before.

### Already in

**The re-run, promoted.** Records that describe one compound through different SMILES are merged before anything is
fitted, which takes the data set from 859 rows to 827 compounds and moves every number in the paper.
The shared fold table is read from the folder of the run rather than from the repository, so two steps can no longer
read a stale one. The outputs of that execution replace the previous ones throughout `results/`, `latex/` and
`figures/`, and `rerun_20261111/` now carries the record of how the nine-day execution went.

**Claims matched to the statistics that support them.** The family of hypotheses each Holm adjustment is computed in
is declared in the Methods and in the captions, together with what a wider family would give. The end point of the
leakage ladder is read against the reference that differs from it in the feature selection alone, using control arms
the ladder already fitted, which separates the contribution of the selection from that of the augmentation. The
comparisons between the graph networks and the fingerprint ensembles are described the same way wherever they appear,
the equivalences in MAE are reported as the equivalences they are, and the abstract no longer states an equivalence
the tests did not establish or a comparison the design does not make.

**Cost, separated into the three questions it answers.** Evaluating a family under this protocol, occupying the
machine, and fitting one model once are different measurements with different winners, and the paper now says which
one each figure answers. Three durations that were written by hand and had drifted from the promoted run leave the
prose, and the repository remains the place where the cost of every step is documented.

**Positioning.** The audit is placed against the leakage literature it belongs to, and against the three works that
come closest to closing the same gap.

**Each citation says what its source shows.** Three references described something other than what they report, and
each is now used for its own result: the low-data constraint no longer rests on a paper arguing the opposite, a
comparison drawn from image analysis is labelled as such, and the clause on representation against model effect is
bounded to the endpoints that support it. Two further claims are corrected against their own evidence. The neural
side of the benchmark is eight models and not seven, since the two variants of the original deep ensemble run on the
shared folds like every other model, and the Methods enumerate them. The equivalence margin in $R^2$ was justified as
a quarter of the spread between the best and the worst representation when it is in fact slightly wider than that
whole spread, so the justification is rebuilt on the fold-to-fold standard deviation and the paper states what an
equivalence at this margin does not assert. The test behind the outlier-sensitivity table is described as the test
that runs rather than as a Welch test, and the grouping that defines the outer folds now reports how much it
constrains the splits.

**Fixed.** `qsartools.leakage` and the generalized ladder step were imported by a committed test without being
tracked, so an export of the repository failed to collect its own test suite.

**The generalization cohort** reported as a section of its own: twelve MoleculeACE targets, with the asymmetry of the
claim stated in the Methods, since the leakage half is audited on one study while the model-family half is what
generalizes. Step 22 aggregates them into the tables and macros of that section, and steps 20 to 22 are registered in
`run_pipeline.py` so that a reviewer reaches them from the single entry point. The title and the closing claim of the
abstract change with the scope of the paper.

**Every number that stood on one measurement now has a spread.** The graph-model benchmark was executed four times
in all, one at a time, and the range it varies over is measured rather than asserted; it turns out to be of the same
size as the difference between the pretrained network and the fingerprint ensemble, which the Methods now say. The
selection leak was measured again on five hold-out partitions: it inflates the score on every one of them, by
amounts that differ by a factor of four, so the discussion compares averages and not partitions. The error of the
deployed model is reported inside and outside its applicability domain, which the third OECD principle asks for and
the hold-out already supported; the domain does not separate the two. And every equivalence test is repeated at a
narrower and a wider margin, which shows that the one equivalence the paper claims does not survive the narrow one
and that the wide one would declare almost every pair of models alike.

### Still to do before v1.0.0

- The stronger neural baselines (pretrained CheMeleon, five-seed ensemble) on every target of the cohort, so that the
  comparison is against the models that reached parity on TgDHFR and not only against the untuned graph network.
- The data-availability statement, which today gives the repository URL alone and has to carry the version DOI of the
  submission release and the commit it points at.

The journal is *Journal of Cheminformatics*, whose layout is `paper_springer.tex`: that fixes the numbered
bibliography, the 350-word cap the abstract is written to and the `Contribution` heading it carries.

## v0.9.0 — 2026-11-09

[DOI 10.5281/zenodo.24083751](https://doi.org/10.5281/zenodo.24083751) · 243 commits since 2025-12-12

First archived snapshot, published to verify the archiving circuit before submission.

**The analysis.** The audit of the published TgDHFR pipeline, with each leak removed one at a time and the score of
every rung of the ladder. The leakage-free benchmark of four molecular representations under 5×5 nested
cross-validation, with Nadeau–Bengio corrected paired tests, Holm adjustment and equivalence tests. Neural baselines
on the same folds: the default and tuned D-MPNN, a five-seed ensemble, a descriptor-augmented network and a graph
network initialized from a pretrained foundation model. Scaffold-grouped and outlier-sensitivity re-runs, and
y-randomization in four forms. Virtual screening of an FDA-approved library with its applicability domain, conformal
prediction intervals, docking and ADMET profiling. The published 80/20 split of twelve MoleculeACE targets, including
the activity-cliff subsets.

**The manuscript machinery.** Every number in the text is a macro the pipeline writes: the settings through step 00.1,
the measurements through the step that measures them. `MACROS.md` indexes all of them with their current value,
whether the text cites them and the command that regenerates each family. The supplement's table and figure numbers
are resolved with `\ref` across documents instead of typed in. 408 tests refuse a hand-written number, a macro that
disagrees with its code, an incoherent set of results, a compound named in the prose that is no longer in the data,
and a title that differs between the manuscript and the archive metadata.

**Not final at this point.** The per-target nested cross-validation of the generalization cohort was still running,
and the section that reports it was not written; results, discussion and conclusions change with it.
