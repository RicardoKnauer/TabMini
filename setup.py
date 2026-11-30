from setuptools import setup

setup(
    name='tabmini',
    version='0.1.0',
    # Supported range: Python 3.10 and 3.11 (autogluon==1.0.0 requires <3.12;
    # both interpreters are verified with the full dependency set).
    python_requires='>=3.10,<3.12',
    url='https://github.com/RicardoKnauer/TabMini',
    author='Ricardo Knauer, Marvin Grimm, Abdelrahman Elsharkawi',
    author_email='ricardo.knauer@htw-berlin.de',
    description='TabMini: A Benchmark Suite for Evaluating and Analyzing the Data Efficiency of Tabular Classifiers',
    # Explicit list: find_packages() would sweep in build/lib/..., workdir, etc.
    packages=["tabmini", "tabmini.analysis", "tabmini.data", "tabmini.estimators"],
    install_requires=[
        "autoprognosis==0.1.21",
        "pandas==2.1.4",
        "pmlb==1.0.1.post3",
        "tabpfn==0.1.11",
        "scikit-learn==1.4.1.post1",
        "numpy==1.26.4",
        "autogluon==1.0.0",
        "hyperfast==1.0.2",
        "pymfe==0.4.4",
        "lightgbm==3.3.1",
        "xgboost==2.0.3",
        "catboost==1.2.3",
        # Fresh (non-POSIX) fold workers transfer the estimator through a
        # payload file: cloudpickle can reconstruct custom estimators
        # defined in the calling script's __main__, plain pickle cannot.
        "cloudpickle==3.1.3",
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
