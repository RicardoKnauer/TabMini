import subprocess
from pathlib import Path
from datetime import datetime
import pandas as pd

DATASET_KEY = "PMLB dataset"


def run_experiment_in_env(env_name, output_path, time_limit):
    return subprocess.Popen(['bash', 'run_experiment.sh', env_name, Path(output_path).as_posix(), str(time_limit)])


def update_results(path, time_limit, framework, subject_column="Logistic Regression"):
    """Aggregate a framework's result file into the per-time-budget summary file.

    The per-time-budget file (``aggregated_results_{time_limit}.csv`` in the
    parent of ``path``) accumulates one row per dataset. Each framework call is
    an idempotent upsert of its own score column keyed by the dataset column:
    re-running the same framework replaces only that column's values, the merge
    can never produce ``_x``/``_y`` suffix columns, and the file is written with
    a deterministic column order — an existing framework column keeps its
    position and a new one is appended — so re-running the same framework
    reproduces the file byte-for-byte.

    Raises:
        FileNotFoundError: if ``path/results_{time_limit}.csv`` does not exist.
        ValueError: if the dataset key, the subject column, or the framework
            column is missing from the input (or from an existing aggregate).
    """
    path = Path(path)
    results_file = path / f"results_{time_limit}.csv"
    if not results_file.exists():
        raise FileNotFoundError(f"Results file not found: {results_file}")

    results = pd.read_csv(results_file)
    required = [DATASET_KEY, subject_column, framework]
    missing = [col for col in required if col not in results.columns]
    if missing:
        raise ValueError(f"Results file {results_file} is missing required column(s): {missing}.")

    aggregated_results_file = path.parent / f"aggregated_results_{time_limit}.csv"

    if aggregated_results_file.exists():
        aggregated_results = pd.read_csv(aggregated_results_file)
        missing_agg = [col for col in [DATASET_KEY, subject_column] if col not in aggregated_results.columns]
        if missing_agg:
            raise ValueError(
                f"Aggregated results file {aggregated_results_file} is missing required column(s): "
                f"{missing_agg}. Delete the file and re-run."
            )
        # Upsert only the framework column, keyed by dataset. Dropping the stale
        # column from the aggregate and limiting the incoming frame to the key
        # plus the framework column guarantees the merge cannot emit _x/_y
        # suffixes, and repeated runs of the same framework simply refresh it.
        cols_before = list(aggregated_results.columns)
        incoming = results[[DATASET_KEY, framework]].drop_duplicates(subset=[DATASET_KEY])
        merged = aggregated_results.drop(columns=[framework], errors="ignore").merge(
            incoming, on=DATASET_KEY, how="left")
        # Deterministic column order: a framework column that already exists
        # keeps its position; a new framework column is appended at the end.
        # (A plain merge would move the refreshed column to the end, so the
        # file would differ byte-for-byte on every re-run of the same
        # framework even though its values are unchanged.)
        final_order = cols_before if framework in cols_before else cols_before + [framework]
        aggregated_results = merged[final_order]
    else:
        # The first framework in this budget creates the aggregate. Collapse
        # duplicate dataset rows here too, so the file has one row per dataset
        # from the start (matching the upsert path's invariant).
        aggregated_results = results.drop_duplicates(subset=[DATASET_KEY])

    aggregated_results_file.parent.mkdir(exist_ok=True)
    aggregated_results.to_csv(aggregated_results_file, index=False)
    return aggregated_results


def main(frameworks=None, time_limits=None):
    if frameworks is None:
        frameworks = ['xgboost', 'lightgbm', 'catboost']
    if time_limits is None:
        time_limits = [120]

    datetime_str = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    wsl_path = Path("workdir" , f"Exp_{datetime_str}")
    full_path = Path.cwd() / wsl_path

    for time_limit in time_limits:
        processes = []

        for env in frameworks:
            output_path = full_path / env
            output_path.mkdir(parents=True, exist_ok=True)
            process = run_experiment_in_env(env, Path(wsl_path, env), time_limit)
            processes.append((process, env, output_path, time_limit))

        for process, env, output_path, time_limit in processes:
            process.wait()
            if process.returncode != 0:
                print(
                    f"Experiment '{env}' (time limit {time_limit}s) FAILED with exit code "
                    f"{process.returncode}; results not aggregated."
                )
                continue
            update_results(output_path, time_limit, env)

    print("All experiments completed and results updated.")


if __name__ == "__main__":
    main()
