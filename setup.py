from setuptools import setup

setup(
    name='tabmini',
    version='0.1.1',
    # Supported range: Python 3.11 only. 3.10 is dropped because the shared
    # pins numpy==2.3.5 / scipy==1.17.1 require >=3.11; 3.12 is not targeted
    # because the pinned set (incl. the newest 3.11-compatible XGBoost,
    # 3.2.0) is validated on 3.11.
    python_requires='>=3.11,<3.12',
    url='https://github.com/RicardoKnauer/TabMini',
    author='Ricardo Knauer, Marvin Grimm, Abdelrahman Elsharkawi',
    author_email='ricardo.knauer@htw-berlin.de',
    description='TabMini: A Benchmark Suite for Evaluating and Analyzing the Data Efficiency of Tabular Classifiers',
    # Explicit list: find_packages() would sweep in build/lib/..., workdir, etc.
    packages=["tabmini", "tabmini.analysis", "tabmini.data", "tabmini.estimators"],
    install_requires=[
        "autoprognosis==0.1.22",
        "pandas==2.3.3",
        "pmlb==1.0.1.post3",
        "tabpfn-client==0.11.2",
        "scikit-learn==1.6.1",
        "numpy==2.3.5",
        "scipy==1.17.1",
        "autogluon.tabular[lightgbm,catboost,fastai,tabm]==1.6.3",
        "hyperfast==1.1.1",
        "torch==2.13.0",
        "pymfe==0.4.4",
        "lightgbm==4.7.0",
        "xgboost==3.2.0",
        # Fresh (non-POSIX) fold workers transfer the estimator through a
        # payload file: cloudpickle can reconstruct custom estimators
        # defined in the calling script's __main__, plain pickle cannot.
        "cloudpickle==3.1.3",
        "catboost==1.2.10",
        # Transitive pins: the `jupyter` metapackage (autoprognosis ->
        # hyperimpute) puts pip 23.x into a 45+ minute backtracking storm on a
        # clean 3.11 env when its members are unpinned. These pins select the
        # current wheel-only generation and make resolution fast and
        # deterministic.
        "jupyter==1.0.0",
        "jupyterlab>=4.0,<5",
        "notebook>=7.0,<8",
        "nbconvert>=7.0,<8",
        "nbclient>=0.9,<0.11",
        "nbformat>=5.9,<6",
    ],
)
