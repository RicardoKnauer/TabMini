#!/bin/bash
# Build and run the tabmini container for one framework, persisting results to a host directory.
# Usage: ./execute_tabmini.sh <framework> [output_dir] [time_limit]
set -euo pipefail

framework="${1:-}"
output_dir="${2:-$PWD/results}"
time_limit="${3:-3600}"

# The script locates its own directory: it can be invoked from any CWD
# (the output dir is resolved against the caller's CWD, the build context
# against the script's).
script_dir="$(cd "$(dirname "$0")" && pwd)"

if [ -z "$framework" ]; then
    echo "Usage: $0 <framework> [output_dir] [time_limit]" >&2
    echo "Available frameworks: xgboost lightgbm catboost tabpfn hyperfast autogluon autoprognosis" >&2
    exit 1
fi
if [ ! -d "$script_dir/requirements" ]; then
    echo "ERROR: this script must live in the tabmini/ directory (it needs requirements/ and the Dockerfile next to it)" >&2
    exit 1
fi
if [ ! -f "$script_dir/requirements/requirements_${framework}.txt" ]; then
    echo "ERROR: unknown framework '${framework}' (no requirements/requirements_${framework}.txt)" >&2
    exit 1
fi
if ! [[ "$time_limit" =~ ^[0-9]+$ ]] || [ "$time_limit" -le 0 ]; then
    echo "ERROR: time_limit must be a positive integer number of seconds (got '${time_limit}')" >&2
    exit 1
fi

# The tabpfn framework runs against the hosted TabPFN API: the container
# needs a token. Require it here, before any docker work, so a missing
# token fails fast with a clear message instead of every fold timing out
# inside the container. The value is forwarded as an env var only and
# never printed.
if [ "$framework" = "tabpfn" ] && [ -z "${TABPFN_TOKEN:-}" ]; then
    echo "ERROR: framework 'tabpfn' requires the TabPFN API token: set TABPFN_TOKEN (generate one at https://platform.priorlabs.ai/account/api-keys) and re-run." >&2
    exit 1
fi

token_flags=()
if [ "$framework" = "tabpfn" ]; then
    token_flags=(-e TABPFN_TOKEN)
fi

# Resolve the output directory to an absolute host path before mounting:
# docker -v with a relative path can resolve against the wrong context, and
# only an absolute mount is unambiguous for the daemon (spaces are fine as
# long as the path is quoted, which we do everywhere it is used).
# `realpath -m` allows the directory to not exist yet; we create it next.
output_dir="$(realpath -m "$output_dir")"
mkdir -p "$output_dir" || { echo "ERROR: cannot create output dir '${output_dir}'" >&2; exit 1; }

# Run the container as the current user so files written to the mounted
# volume stay owned by the caller (avoids permission issues with the output).
uid=$(id -u)
gid=$(id -g)

echo "Building image tabmini_${framework} ..."
if ! docker build -t "tabmini_${framework}" --build-arg "METHOD=${framework}" "$script_dir"; then
    echo "ERROR: docker build failed for '${framework}'" >&2
    exit 1
fi

echo "Running framework '${framework}' (time limit ${time_limit}s) ..."
# HOME=/tmp: arbitrary caller uids usually have no passwd entry (hence no HOME),
# and /tmp is the one directory guaranteed writable by any uid.
# No -it: automated runs (orchestrate.py) must not require a TTY.
set +e
# --init: tini as PID 1. The entrypoint is a bare python, which never
# wait()s: orphaned grandchildren inside the container would stay zombies
# that the scorer's process-group scan counts as occupied work.
docker run --rm --init -u "${uid}:${gid}" -e HOME=/tmp \
  ${token_flags[@]+"${token_flags[@]}"} \
  -v "${output_dir}:/out_result" "tabmini_${framework}" "$framework" /out_result "$time_limit"
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
    echo "ERROR: container run failed with exit code ${rc}" >&2
    exit "$rc"
fi

results_file="$output_dir/results_${time_limit}.csv"
if [ ! -s "$results_file" ]; then
    echo "ERROR: expected results file ${results_file} but it is missing or empty" >&2
    exit 1
fi
echo "Results persisted to ${results_file}"
