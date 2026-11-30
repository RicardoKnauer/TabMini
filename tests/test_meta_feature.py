import numpy as np
import pandas as pd
import pytest

from tabmini.analysis import meta_feature


def _make_dataset(n, seed):
    rs = np.random.RandomState(seed)
    X = pd.DataFrame(rs.rand(n, 8))
    y = pd.DataFrame(((X.iloc[:, 0].values + 0.3 * X.iloc[:, 1].values) > 0.6))
    return X, y


@pytest.fixture(scope="module")
def data():
    sizes = [60, 120, 240, 480, 960]
    dataset = {f"ds_{i}_{n}": _make_dataset(n, seed=i) for i, n in enumerate(sizes)}
    scores_by_size = {
        # strictly monotone in the dataset index (hence in nr_inst)
        "method_pos": [0.51, 0.55, 0.59, 0.63, 0.67],
        "method_neg": [0.67, 0.63, 0.59, 0.55, 0.51],
        "subject": [0.5] * 5,
    }
    results_wide = pd.DataFrame(scores_by_size, index=list(dataset.keys()))
    return dataset, results_wide


@pytest.fixture(scope="module")
def meta_features(data):
    dataset, _ = data
    return meta_feature._get_meta_features_of(dataset)


@pytest.fixture(scope="module")
def analysis(data, meta_features):
    dataset, results_wide = data
    # Same composition as the public get_meta_feature_analysis, but reusing
    # the already-computed meta-feature frame (the MFE fit is the slow part).
    return meta_feature._calculate_correlation_of_features(
        meta_features, results_wide, "spearman", "subject")


def test_output_shape_and_numeric_dtype(analysis):
    assert isinstance(analysis, pd.DataFrame)
    assert set(["method_pos", "method_neg", "subject"]) <= set(analysis.index)
    for col in ["nr_inst", "inst_to_attr", "EPV"]:
        assert col in analysis.columns, col
        assert analysis[col].dtype == float, f"{col} must stay float after the transpose"
    # The derived diff_* columns must never leak into the reported features.
    assert not any(str(c).startswith("diff_") for c in analysis.columns)


def test_positive_correlation_kept_positive(analysis):
    val = analysis.loc["method_pos", "nr_inst"]
    assert val == pytest.approx(1.0, abs=1e-9), \
        f"monotone-increasing scores vs nr_inst must correlate +1, got {val}"


def test_negative_correlation_kept_negative(analysis):
    val = analysis.loc["method_neg", "nr_inst"]
    assert val == pytest.approx(-1.0, abs=1e-9), \
        f"monotone-decreasing scores vs nr_inst must correlate -1, got {val} " \
        "(sign regression: absolute values must not be stored)"
    # inst_to_attr = nr_inst / nr_attr with constant nr_attr: same sign.
    assert analysis.loc["method_neg", "inst_to_attr"] < 0


def test_all_reported_coefficients_are_signed_spearman(data, meta_features, analysis):
    """Every reported coefficient must equal the SIGNED Spearman of the
    corresponding meta-feature with the method's diff vs the subject.

    This is the invariant the sign regression breaks: an abs() bug would
    report +1 where the true correlation is -1.
    """
    _, results_wide = data
    for method in ["method_pos", "method_neg", "subject"]:
        frame = meta_features.copy()
        frame["diff"] = results_wide[method] - results_wide["subject"]
        expected = frame.corr("spearman")["diff"]
        row = analysis.loc[method]
        for col in analysis.columns:
            if col == "method" or str(col).startswith("diff_"):
                continue
            if col not in expected.index:
                continue
            stored = row[col]
            if pd.isna(stored):
                continue
            assert stored == pytest.approx(expected[col], abs=1e-9), (
                f"{method}/{col}: stored {stored}, expected signed spearman "
                f"{expected[col]}"
            )
