"""How a redirected step finds the shared fold table of its own run.

Steps 17 and SC17 score the outer folds exported by step 14. That table is written once, in the main output folder of
the run, while a variant step redirects its own outputs to a subfolder — so the path has to be passed in, not derived
from the repository root. Reading it from ROOT made the 2026-11-11 re-run score the published folds instead of its own,
without failing: the fold ids matched, only the compounds differed. These tests pin the wiring that prevents it.
"""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP17 = os.path.join(ROOT, "scripts", "tf", "17_dnn_nested_cv.py")


@pytest.fixture
def fresh_imports():
    """Let a test re-import paths_config under a different environment without leaking it to the next test."""
    names = ("paths_config", "logger_utils", "step17")
    saved = {n: sys.modules.get(n) for n in names}
    yield names
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def load_step17(fresh_imports, monkeypatch, out_dir, main_out_dir):
    """Import step 17 under the environment run_pipeline.py would start it with, and return the module."""
    monkeypatch.setenv("MLGNN_OUT_DIR", out_dir)
    if main_out_dir is None:
        monkeypatch.delenv("MLGNN_MAIN_OUT_DIR", raising=False)
    else:
        monkeypatch.setenv("MLGNN_MAIN_OUT_DIR", main_out_dir)
    for name in fresh_imports:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("step17", STEP17)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runner():
    spec = importlib.util.spec_from_file_location("runner", os.path.join(ROOT, "run_pipeline.py"))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_a_variant_reads_the_fold_table_of_the_main_folder(tmp_path, monkeypatch, fresh_imports):
    main = tmp_path / "rerun"
    module = load_step17(fresh_imports, monkeypatch, str(main / "scaffold"), str(main))
    assert module.FOLDS_CSV == str(main / "results" / "14_outer_folds.csv")


def test_a_plain_run_reads_its_own_fold_table(tmp_path, monkeypatch, fresh_imports):
    run = tmp_path / "rerun"
    module = load_step17(fresh_imports, monkeypatch, str(run), None)
    assert module.FOLDS_CSV == str(run / "results" / "14_outer_folds.csv")


def test_the_scaffold_branch_passes_the_main_folder():
    runner = load_runner()
    redirected = [(step, env) for step, _, env in runner.SCAFFOLD if "MLGNN_OUT_DIR" in env]
    assert redirected, "no scaffold step redirects its outputs any more; this test has lost its subject"
    for step, env in redirected:
        assert env.get("MLGNN_MAIN_OUT_DIR") == runner.MAIN_OUT_DIR, \
            f"{step} writes to a subfolder but is not told where the fold table of the run is"
