import numpy as np
import pandas as pd
import pytest

from orchestrate import update_results, main as orchestrate_main


DATASET_KEY = "PMLB dataset"


def _results_csv(tmp_path, framework, time_limit, datasets, subject_score=0.5):
    """Write a per-framework results_<limit>.csv the way example.py would."""
    out = tmp_path / framework
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            DATASET_KEY: ds,
            "Logistic Regression": subject_score,
            framework: 0.6 + i * 0.01,
        }
        for i, ds in enumerate(datasets)
    ]
    pd.DataFrame(rows).to_csv(out / f"results_{time_limit}.csv", index=False)
    return out


def _agg_path(exp_dir, time_limit):
    return exp_dir / f"aggregated_results_{time_limit}.csv"


# ---------------------------------------------------------------------------
# update_results: upsert semantics
# ---------------------------------------------------------------------------

def test_first_framework_creates_budget_file(tmp_path):
    exp = tmp_path / "exp"
    _results_csv(exp, "xgboost", 120, ["ds_a", "ds_b"])
    agg = update_results(exp / "xgboost", 120, "xgboost")
    assert list(agg.columns) == [DATASET_KEY, "Logistic Regression", "xgboost"]
    assert len(agg) == 2


def test_second_framework_adds_column_without_suffixes(tmp_path):
    exp = tmp_path / "exp"
    _results_csv(exp, "xgboost", 120, ["ds_a", "ds_b"])
    _results_csv(exp, "catboost", 120, ["ds_a", "ds_b"])
    update_results(exp / "xgboost", 120, "xgboost")
    agg = update_results(exp / "catboost", 120, "catboost")
    assert sorted(agg.columns) == sorted(
        [DATASET_KEY, "Logistic Regression", "xgboost", "catboost"])
    assert not any(c.endswith(("_x", "_y")) for c in agg.columns), agg.columns
    assert len(agg) == 2


def test_re_run_is_byte_identical_with_framework_column_before_subject(tmp_path):
    """Real ``results_<limit>.csv`` shape (example.py): the framework column
    comes BEFORE the subject column. A merge that moves the refreshed column
    to the end would silently change the file's column order on every
    re-run of the same framework — re-aggregation must be byte-identical.
    """
    exp = tmp_path / "exp"
    out = exp / "xgboost"
    out.mkdir(parents=True)
    pd.DataFrame({
        DATASET_KEY: ["ds_a", "ds_b"],
        "xgboost": [0.7, 0.8],
        "Logistic Regression": [0.6, 0.65],
    }).to_csv(out / "results_120.csv", index=False)

    agg = update_results(out, 120, "xgboost")
    agg_file = _agg_path(exp, 120)
    first = agg_file.read_bytes()
    assert list(agg.columns) == [DATASET_KEY, "xgboost", "Logistic Regression"]

    # Same framework, same data: byte-identical re-aggregation.
    update_results(out, 120, "xgboost")
    assert agg_file.read_bytes() == first

    # A second framework appends its column at the end; re-running it is
    # byte-identical as well.
    out2 = exp / "catboost"
    out2.mkdir()
    pd.DataFrame({
        DATASET_KEY: ["ds_a", "ds_b"],
        "catboost": [0.75, 0.85],
        "Logistic Regression": [0.6, 0.65],
    }).to_csv(out2 / "results_120.csv", index=False)
    agg = update_results(out2, 120, "catboost")
    assert list(agg.columns) == [
        DATASET_KEY, "xgboost", "Logistic Regression", "catboost"]
    second = agg_file.read_bytes()
    update_results(out2, 120, "catboost")
    assert agg_file.read_bytes() == second


def test_re_run_same_framework_is_idempotent_upsert(tmp_path):
    exp = tmp_path / "exp"
    _results_csv(exp, "xgboost", 120, ["ds_a", "ds_b"])
    update_results(exp / "xgboost", 120, "xgboost")

    # Re-run with changed scores: the column is refreshed in place.
    first = exp / "xgboost" / "results_120.csv"
    df = pd.read_csv(first)
    df.loc[df[DATASET_KEY] == "ds_a", "xgboost"] = 0.99
    df.to_csv(first, index=False)
    agg = update_results(exp / "xgboost", 120, "xgboost")

    assert len(agg) == 2, "re-run must not duplicate dataset rows"
    assert not any(c.endswith(("_x", "_y")) for c in agg.columns), agg.columns
    val = agg.loc[agg[DATASET_KEY] == "ds_a", "xgboost"].iloc[0]
    assert val == pytest.approx(0.99)


def test_duplicate_dataset_rows_in_input_are_collapsed(tmp_path):
    exp = tmp_path / "exp"
    out = exp / "xgboost"
    out.mkdir(parents=True)
    pd.DataFrame([
        {DATASET_KEY: "ds_a", "Logistic Regression": 0.5, "xgboost": 0.6},
        {DATASET_KEY: "ds_a", "Logistic Regression": 0.5, "xgboost": 0.6},
    ]).to_csv(out / "results_120.csv", index=False)
    agg = update_results(exp / "xgboost", 120, "xgboost")
    assert len(agg) == 1


def test_budgets_are_scoped_separately(tmp_path):
    exp = tmp_path / "exp"
    _results_csv(exp, "xgboost", 120, ["ds_a", "ds_b"])
    _results_csv(exp, "xgboost", 240, ["ds_a", "ds_b"])
    agg_120 = update_results(exp / "xgboost", 120, "xgboost")
    agg_240 = update_results(exp / "xgboost", 240, "xgboost")

    assert _agg_path(exp, 120).exists() and _agg_path(exp, 240).exists()
    assert len(agg_120) == 2 and len(agg_240) == 2
    # And running the 240 budget a second time must not touch the 120 file.
    before = _agg_path(exp, 120).read_bytes()
    update_results(exp / "xgboost", 240, "xgboost")
    assert _agg_path(exp, 120).read_bytes() == before


def test_missing_results_file_raises(tmp_path):
    exp = tmp_path / "exp"
    (exp / "xgboost").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        update_results(exp / "xgboost", 120, "xgboost")


def test_missing_required_input_column_raises(tmp_path):
    exp = tmp_path / "exp"
    out = exp / "xgboost"
    out.mkdir(parents=True)
    pd.DataFrame({DATASET_KEY: ["ds_a"], "Logistic Regression": [0.5]}
                 ).to_csv(out / "results_120.csv", index=False)
    with pytest.raises(ValueError, match="xgboost"):
        update_results(exp / "xgboost", 120, "xgboost")


def test_corrupt_aggregate_raises_instead_of_merging(tmp_path):
    exp = tmp_path / "exp"
    _results_csv(exp, "xgboost", 120, ["ds_a"])
    # An existing aggregate that lost its subject column must be rejected.
    _agg_path(exp, 120).write_text(f"{DATASET_KEY}\nds_a\n")
    with pytest.raises(ValueError, match="missing required column"):
        update_results(exp / "xgboost", 120, "xgboost")


# ---------------------------------------------------------------------------
# main(): multi-framework, multi-budget, failure propagation
# ---------------------------------------------------------------------------

class _FakeProcess:
    """Stands in for the run_experiment.sh Popen handle.

    ``wait()`` simulates the container finishing: it writes the results file
    into the (relative) output path, or leaves nothing behind when the run
    is marked as failed.
    """

    def __init__(self, env, output_path, time_limit, fail=False):
        self.env = env
        self.output_path = output_path
        self.time_limit = time_limit
        self._fail = fail
        self.returncode = None

    def wait(self):
        if self._fail:
            self.returncode = 1
            return
        out = self.output_path
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            DATASET_KEY: ["ds_a", "ds_b"],
            "Logistic Regression": [0.5, 0.5],
            self.env: [0.6, 0.7],
        }).to_csv(out / f"results_{self.time_limit}.csv", index=False)
        self.returncode = 0


def test_main_multi_budget_skips_failed_run(tmp_path, monkeypatch, capsys):
    import orchestrate

    monkeypatch.chdir(tmp_path)

    def fake_run(env, output_path, time_limit):
        # catboost fails at every budget; everything else succeeds.
        return _FakeProcess(env, output_path, time_limit, fail=(env == "catboost"))

    monkeypatch.setattr(orchestrate, "run_experiment_in_env", fake_run)
    orchestrate_main(frameworks=["xgboost", "catboost"], time_limits=[120, 240])

    # Both budgets got an aggregate file (created by the xgboost runs)...
    exp_dirs = list((tmp_path / "workdir").glob("Exp_*"))
    assert len(exp_dirs) == 1
    exp = exp_dirs[0]
    assert _agg_path(exp, 120).exists()
    assert _agg_path(exp, 240).exists()

    # ...containing xgboost but NOT catboost (failed runs are not aggregated).
    for budget in (120, 240):
        agg = pd.read_csv(_agg_path(exp, budget))
        assert "xgboost" in agg.columns
        assert "catboost" not in agg.columns
        assert not any(c.endswith(("_x", "_y")) for c in agg.columns)
        assert len(agg) == 2

    out = capsys.readouterr().out
    assert "catboost" in out and "FAILED" in out
