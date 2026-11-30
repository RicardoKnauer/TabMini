#!/bin/bash
#
# Compatibility wrapper around execute_tabmini.sh with the same interface:
#
#   ./run_experiment.sh <framework> <results_dir> <time_limit>
#
# All logic (argument validation, absolute output-path resolution, docker
# build, container run, results verification, exit-code propagation) lives in
# execute_tabmini.sh. `exec` replaces this shell with the target, so this
# script's exit status is identical to execute_tabmini.sh's — that is what
# orchestrate.py relies on to detect failed experiments and skip their
# aggregation.
set -u
script_dir="$(cd "$(dirname "$0")" && pwd)"
exec bash "${script_dir}/execute_tabmini.sh" "$@"
