from typing import Literal
import numpy as np

import pandas as pd
from pymfe.mfe import MFE

from tabmini.types import TabminiDataset


def get_meta_feature_analysis(
        dataset: TabminiDataset,
        results_wide: pd.DataFrame,
        method_to_compare: str,
        correlation_method: Literal["pearson", "kendall", "spearman"] = "spearman"
) -> pd.DataFrame:
    """
    Analyze the meta features of the datasets.
    :param dataset: The dataset that was used for comparing the methods.
    :param results_wide: DataFrame with the results of all the methods on given dataset.
    :param method_to_compare: The method to be compared with the others.
    :param correlation_method: The correlation method to be used. Default is "spearman".
    :return: DataFrame with the results of the analysis. The columns are: method, coeffs, nr_inst, inst_to_attr, EPV.
    """

    meta_features_of_dataset = _get_meta_features_of(dataset)

    correlations = _calculate_correlation_of_features(
        meta_features_of_dataset,
        results_wide,
        correlation_method,
        method_to_compare
    )

    return correlations


def _get_meta_features_of(dataset: TabminiDataset) -> pd.DataFrame:
    meta_features = []
    column_names = None

    for _, (X, y) in dataset.items():
        mfe = MFE(groups="all", summary="all", num_cv_folds=3, random_state=42)
        X = np.array(X)
        # Not all PMLB targets are encoded as 0/1 (e.g. "hepatitis" uses 1/2), so binarize
        # the target the same way the scorer does before using it.
        y = (np.array(y) == np.array(y).max()).astype(int)
        ft = mfe.fit(X, y).extract(suppress_warnings=True)

        if column_names is None:
            column_names = ft[0] + ["EPV"]

        row = ft[1] + [min(sum(y), len(y) - sum(y))]
        meta_features.append(row)

    # Create a DataFrame with the meta-features
    results_meta_features = pd.DataFrame(meta_features, columns=column_names, index=list(dataset.keys()))
    results_meta_features["EPV"] = results_meta_features["EPV"] / results_meta_features["nr_attr"]

    return results_meta_features


def _calculate_correlation_of_features(
        meta_features: pd.DataFrame,
        comparison_results: pd.DataFrame,
        correlation_method: Literal["pearson", "kendall", "spearman"],
        method_to_compare: str
) -> pd.DataFrame:
    results = {}

    for method in comparison_results.columns:

        results_meta_features_new = meta_features.copy()

        try:
            comparison_results[method]
        except KeyError:
            continue

        diff_col = f"diff_{method}"
        diff = comparison_results[method] - comparison_results[method_to_compare]
        results_meta_features_new[diff_col] = diff
        coeffs = results_meta_features_new.corr(correlation_method)[diff_col]

        results[method] = {
            'method': method,
            'nr_inst': coeffs['nr_inst'],
            'inst_to_attr': coeffs['inst_to_attr'],
            'EPV': coeffs['EPV']
        }

        # Rank the meta-features by |correlation| with the performance difference.
        # The derived diff_* columns are excluded from the ranking: the
        # self-correlation is a constant 1.0 and would always dominate the top
        # (other methods' diffs would be present only if the frame carried more
        # than one diff column). NaN correlations (e.g. constant meta-features)
        # are dropped by nlargest naturally. The SIGNED correlation of each
        # selected meta-feature is stored.
        meta_feature_coeffs = coeffs[[not str(idx).startswith("diff_") for idx in coeffs.index]]
        largest = meta_feature_coeffs.abs().nlargest(11)
        for m in largest.index:
            results[method][m] = coeffs[m]

    df = pd.DataFrame(results).T
    # The transpose above turns every value column into object dtype (each row
    # mixes the string method name with floats). Restore a numeric dtype so the
    # correlations — including the real NaN values of constant meta-features —
    # are plain floats.
    for col in df.columns:
        if col != "method":
            df[col] = df[col].astype(float)

    return df
