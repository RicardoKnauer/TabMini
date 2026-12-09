#!/bin/bash
# Shell-level regression tests for execute_tabmini.sh and run_experiment.sh.
#
# A stub `docker` on PATH records every invocation and simulates the
# container's effect (writing results_<limit>.csv into the mounted host
# directory), so the suite runs without a daemon, network, or image builds.
#
# Isolation: every script invocation runs from inside a private mktemp
# workdir, so relative output directories — including the scripts' default
# `$PWD/results` — are created there, never in the caller's project. The
# EXIT trap removes only the workdir; this suite must never delete or
# overwrite pre-existing project artifacts (results, logs, checkpoints,
# unrelated files). The regression at the bottom proves that, including on
# early exit.
#
# Covers:
#   * argument validation (missing framework, unknown framework, bad time_limit)
#   * output directory resolution to an absolute host path before the -v mount,
#     including relative paths that contain spaces
#   * no -it (no TTY requirement for automated runs)
#   * container run uses --init (tini as PID 1 reaps orphaned processes)
#   * exit-code propagation: docker build failure, container run failure,
#     missing/empty results file — through both scripts, so orchestrate.py's
#     failure detection sees non-zero statuses
#   * isolation from pre-existing project artifacts (fake-project regression,
#     normal completion and forced early exit)
#
# Run from anywhere:  bash tests/test_scripts.sh
set -u

here="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(dirname "$here")"

workdir="$(mktemp -d "${TMPDIR:-/tmp}/tabmini-scripts-test.XXXXXX")"
# The trap removes the workdir and nothing else: no path outside it may be
# touched, pre-existing or not (see the isolation regression below).
trap 'rm -rf "$workdir"' EXIT

# All invocations run from the workdir: relative output dirs (and the
# scripts' default `$PWD/results`) resolve inside it.
cd "$workdir" || exit 1

# ---------------------------------------------------------------------------
# Stub docker
# ---------------------------------------------------------------------------
stub="$workdir/bin"
mkdir -p "$stub"
cat > "$stub/docker" <<'EOF'
#!/bin/bash
# Test stub. Logs every invocation to $DOCKER_CALL_LOG.
# DOCKER_STUB_MODE: build_fail | run_fail | run_no_file | (empty = success)
echo "docker $*" >> "${DOCKER_CALL_LOG:?DOCKER_CALL_LOG unset}"
[ $# -lt 1 ] && exit 0
sub="$1"; shift
case "$sub" in
    build)
        [ "${DOCKER_STUB_MODE:-}" = "build_fail" ] && exit 1
        exit 0
        ;;
    run)
        [ "${DOCKER_STUB_MODE:-}" = "run_fail" ] && exit 42
        prev=""
        outdir=""
        for a in "$@"; do
            [ "$prev" = "-v" ] && outdir="${a%%:*}"
            prev="$a"
        done
        limit="${@: -1}"
        if [ -n "$outdir" ] && [ "${DOCKER_STUB_MODE:-}" != "run_no_file" ]; then
            mkdir -p "$outdir"
            { echo "PMLB dataset,linear,framework"
              echo "ds,0.5,0.9"; } > "$outdir/results_${limit}.csv"
        fi
        exit 0
        ;;
    *)
        exit 0
        ;;
esac
EOF
chmod +x "$stub/docker"

# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------
PASS=0
FAIL=0
# Test-only hook (used by the isolation regression below): when
# TEST_SCRIPTS_EARLY_EXIT is a positive number, exit 7 after the Nth passed
# assertion — firing the EXIT trap mid-suite. 0/unset disables it.
EARLY_EXIT_N="${TEST_SCRIPTS_EARLY_EXIT:-0}"
ok() {
    PASS=$((PASS+1)); echo "ok   - $1"
    if [ "$EARLY_EXIT_N" -gt 0 ] && [ "$PASS" -ge "$EARLY_EXIT_N" ]; then
        echo "(early-exit hook: stopping after $PASS assertions)"
        exit 7
    fi
}
bad() { FAIL=$((FAIL+1)); echo "FAIL - $1" >&2; }
assert_eq() {
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1 (expected: '$3', got: '$2')"; fi
}
assert_contains() {
    if printf '%s' "$2" | grep -qF -- "$3"; then ok "$1"; else bad "$1 (missing '$3' in output: $2)"; fi
}
assert_not_contains() {
    if printf '%s' "$2" | grep -qF -- "$3"; then bad "$1 (unexpectedly contains '$3')"; else ok "$1"; fi
}
call_docker_log="$workdir/docker-calls.log"

# run_script <script> <args...>
# Sets RUN_OUT, RUN_RC, and LOG (the stub docker's call log content).
run_script() {
    local script="$1"; shift
    RUN_OUT="$(PATH="$stub:$PATH" DOCKER_CALL_LOG="$call_docker_log" \
        DOCKER_STUB_MODE="${STUB_MODE:-}" \
        bash "$repo_root/$script" "$@" 2>&1)"
    RUN_RC=$?
    LOG="$(cat "$call_docker_log" 2>/dev/null || true)"
}

# run_script_token <TABPFN_TOKEN-value|"> <script> <args...>
# Like run_script, but TABPFN_TOKEN is controlled explicitly per invocation
# (the suite's own environment must not leak into these assertions):
# an empty value unsets it (env -u), a non-empty value exports it.
run_script_token() {
    local token="$1"; shift
    local script="$1"; shift
    if [ -z "$token" ]; then
        RUN_OUT="$(env -u TABPFN_TOKEN \
            PATH="$stub:$PATH" DOCKER_CALL_LOG="$call_docker_log" \
            DOCKER_STUB_MODE="${STUB_MODE:-}" \
            bash "$repo_root/$script" "$@" 2>&1)"
    else
        RUN_OUT="$(env TABPFN_TOKEN="$token" \
            PATH="$stub:$PATH" DOCKER_CALL_LOG="$call_docker_log" \
            DOCKER_STUB_MODE="${STUB_MODE:-}" \
            bash "$repo_root/$script" "$@" 2>&1)"
    fi
    RUN_RC=$?
    LOG="$(cat "$call_docker_log" 2>/dev/null || true)"
}

# ---------------------------------------------------------------------------
# 1. Argument validation (no docker involved)
# ---------------------------------------------------------------------------
: > "$call_docker_log"
run_script execute_tabmini.sh
assert_eq "execute_tabmini.sh with no args exits 1" "$RUN_RC" "1"
assert_contains "usage is printed on stderr/stdout" "$RUN_OUT" "<framework> [output_dir] [time_limit]"

run_script execute_tabmini.sh nosuchframework
assert_eq "unknown framework exits 1" "$RUN_RC" "1"
assert_contains "unknown framework message" "$RUN_OUT" "unknown framework 'nosuchframework'"

run_script execute_tabmini.sh xgboost results abc
assert_eq "non-numeric time_limit exits 1" "$RUN_RC" "1"
assert_contains "time_limit error message" "$RUN_OUT" "positive integer number of seconds"

run_script execute_tabmini.sh xgboost results 0
assert_eq "zero time_limit exits 1" "$RUN_RC" "1"

# ---------------------------------------------------------------------------
# 2. Absolute-path resolution of the output dir (relative path with spaces)
# ---------------------------------------------------------------------------
rel="test results dir"
expected_abs="$(realpath -m "$rel")"
: > "$call_docker_log"
run_script execute_tabmini.sh xgboost "$rel" 60
assert_eq "relative+spaces output dir: script exits 0" "$RUN_RC" "0"
assert_contains "docker run mounts the ABSOLUTE host path" "$LOG" "-v ${expected_abs}:/out_result"
assert_contains "docker build was tagged per framework" "$LOG" "build -t tabmini_xgboost"
if printf '%s' "$LOG" | grep -qE -- "run.* (-it| -i )"; then
    bad "docker run must not use -it (automated runs must not need a TTY)"
else
    ok "docker run does not use -it"
fi
assert_contains "docker run uses --init (tini as PID 1 reaps orphaned processes)" \
    "$LOG" "run --rm --init"
assert_contains "success message names the absolute results file" "$RUN_OUT" "Results persisted to ${expected_abs}/results_60.csv"
assert_eq "results file was written to the absolute dir" "$([ -s "${expected_abs}/results_60.csv" ] && echo yes)" "yes"

# Default output dir ($PWD/results) must also be absolutized.
expected_default="$(realpath -m "$PWD/results")"
: > "$call_docker_log"
run_script execute_tabmini.sh xgboost
assert_eq "default output dir run exits 0" "$RUN_RC" "0"
assert_contains "default output dir mounts absolute path" "$LOG" "-v ${expected_default}:/out_result"

# ---------------------------------------------------------------------------
# 3. run_experiment.sh shim: passthrough + absolute resolution
# ---------------------------------------------------------------------------
rel2="test results dir 2"
expected_abs2="$(realpath -m "$rel2")"
: > "$call_docker_log"
run_script run_experiment.sh xgboost "$rel2" 60
assert_eq "shim exits 0 on success" "$RUN_RC" "0"
assert_contains "shim: docker run mounts the ABSOLUTE host path" "$LOG" "-v ${expected_abs2}:/out_result"
assert_contains "shim: build arg METHOD forwarded" "$LOG" "--build-arg METHOD=xgboost"

# ---------------------------------------------------------------------------
# 4. Failure propagation (fresh output dirs, so no stale results file can
#    mask the "missing or empty" check)
# ---------------------------------------------------------------------------
: > "$call_docker_log"
STUB_MODE=build_fail
run_script execute_tabmini.sh xgboost "fail dir build" 60
assert_eq "docker build failure: script exits 1" "$RUN_RC" "1"
assert_contains "docker build failure message" "$RUN_OUT" "ERROR: docker build failed for 'xgboost'"
assert_not_contains "build failure: docker run must NOT be invoked" "$LOG" "run --rm"

: > "$call_docker_log"
STUB_MODE=run_fail
run_script execute_tabmini.sh xgboost "fail dir run" 60
assert_eq "container run failure: exit code 42 propagated" "$RUN_RC" "42"
assert_contains "container run failure message" "$RUN_OUT" "container run failed with exit code 42"

: > "$call_docker_log"
STUB_MODE=run_no_file
run_script execute_tabmini.sh xgboost "fail dir nofile" 60
assert_eq "missing results file: script exits 1" "$RUN_RC" "1"
assert_contains "missing results file message" "$RUN_OUT" "missing or empty"

# The shim must propagate failures identically (orchestrate.py relies on it).
STUB_MODE=build_fail
run_script run_experiment.sh xgboost "fail dir build 2" 60
assert_eq "shim propagates build failure exit code" "$RUN_RC" "1"

STUB_MODE=run_fail
run_script run_experiment.sh xgboost "fail dir run 2" 60
assert_eq "shim propagates container run failure exit code" "$RUN_RC" "42"

# ---------------------------------------------------------------------------
# 5. Hosted TabPFN token handling (TABPFN_TOKEN)
# ---------------------------------------------------------------------------
# Section 4 leaves STUB_MODE set (run_fail); the token groups assert
# success, so reset it.
STUB_MODE=""
: > "$call_docker_log"
run_script_token "" execute_tabmini.sh tabpfn "token dir" 60
assert_eq "tabpfn without TABPFN_TOKEN exits 1" "$RUN_RC" "1"
assert_contains "missing token: message names TABPFN_TOKEN" "$RUN_OUT" "TABPFN_TOKEN"
assert_not_contains "missing token: docker build NOT invoked" "$LOG" "build"
assert_not_contains "missing token: docker run NOT invoked" "$LOG" "run"

: > "$call_docker_log"
run_script_token "fake-secret-token-123" execute_tabmini.sh tabpfn "token dir ok" 60
assert_eq "tabpfn with TABPFN_TOKEN exits 0" "$RUN_RC" "0"
assert_contains "token is forwarded to docker run as an env var" "$LOG" "-e TABPFN_TOKEN"
assert_not_contains "token value never appears in the docker call log" "$LOG" "fake-secret-token-123"
assert_not_contains "token value not leaked in script output" "$RUN_OUT" "fake-secret-token-123"

: > "$call_docker_log"
run_script_token "fake-secret-token-123" execute_tabmini.sh xgboost "token dir other" 60
assert_eq "xgboost run (token in env) still exits 0" "$RUN_RC" "0"
assert_not_contains "no -e TABPFN_TOKEN flag for non-tabpfn frameworks" "$LOG" "TABPFN_TOKEN"

# ---------------------------------------------------------------------------
# 6. Isolation: pre-existing project artifacts survive, including on early exit
# ---------------------------------------------------------------------------
# Runs only in the outermost suite: the fake project below re-runs this
# suite, and the nested run (marked with TABMINI_SCRIPTS_TEST_DEPTH=1)
# skips this section, which is what bounds the recursion.
if [ "${TABMINI_SCRIPTS_TEST_DEPTH:-0}" -eq 0 ]; then
# A fake project (the scripts + this suite + requirements copied in) holds
# pre-existing artifacts: a file inside a results/ dir that doubles as this
# suite's default output dir, and an unrelated dir with a checkpoint file.
# Running the suite against the fake project — to completion, and again
# aborted mid-suite by TEST_SCRIPTS_EARLY_EXIT (the EXIT trap fires) — must
# leave every pre-existing file byte-identical and the dirs in place.
fake="$workdir/fake-project"
mkdir -p "$fake/results" "$fake/legacy"
cp "$repo_root/execute_tabmini.sh" "$repo_root/run_experiment.sh" "$fake/"
cp -r "$repo_root/requirements" "$fake/requirements"
mkdir -p "$fake/tests"
cp "$here/test_scripts.sh" "$fake/tests/"
printf 'pre-existing benchmark artifact\n' > "$fake/results/sentinel.txt"
printf 'legacy model checkpoint bytes\n' > "$fake/legacy/model.ckpt"
sentinel_before="$(sha256sum "$fake/results/sentinel.txt" | cut -d' ' -f1)"
legacy_before="$(sha256sum "$fake/legacy/model.ckpt" | cut -d' ' -f1)"

TABMINI_SCRIPTS_TEST_DEPTH=1 bash "$fake/tests/test_scripts.sh" \
    > "$workdir/fake-normal.log" 2>&1
assert_eq "fake project: suite passes in a relocated context" "$?" "0"
assert_eq "sentinel in pre-existing results/ unchanged after normal run" \
    "$(sha256sum "$fake/results/sentinel.txt" | cut -d' ' -f1)" "$sentinel_before"
assert_eq "unrelated legacy/ artifact unchanged after normal run" \
    "$(sha256sum "$fake/legacy/model.ckpt" | cut -d' ' -f1)" "$legacy_before"
assert_eq "pre-existing dirs still exist after normal run" \
    "$([ -d "$fake/results" ] && [ -d "$fake/legacy" ] && echo yes)" "yes"

TEST_SCRIPTS_EARLY_EXIT=5 TABMINI_SCRIPTS_TEST_DEPTH=1 bash "$fake/tests/test_scripts.sh" \
    > "$workdir/fake-early.log" 2>&1
assert_eq "fake project: early-exit hook aborts mid-suite (exit 7)" "$?" "7"
assert_eq "sentinel in pre-existing results/ unchanged after early exit" \
    "$(sha256sum "$fake/results/sentinel.txt" | cut -d' ' -f1)" "$sentinel_before"
assert_eq "unrelated legacy/ artifact unchanged after early exit" \
    "$(sha256sum "$fake/legacy/model.ckpt" | cut -d' ' -f1)" "$legacy_before"
assert_eq "pre-existing dirs still exist after early exit" \
    "$([ -d "$fake/results" ] && [ -d "$fake/legacy" ] && echo yes)" "yes"

# And a run whose *default* output dir is the pre-existing results/ must
# write next to the sentinel, not replace the dir or its contents.
( cd "$fake" && PATH="$stub:$PATH" DOCKER_CALL_LOG="$workdir/docker-calls.log" \
    bash execute_tabmini.sh xgboost "" 60 > "$workdir/fake-default.log" 2>&1 )
assert_eq "fake project: run using pre-existing results/ as output dir exits 0" "$?" "0"
assert_eq "sentinel survives a run that writes into the same results/" \
    "$(sha256sum "$fake/results/sentinel.txt" | cut -d' ' -f1)" "$sentinel_before"
assert_eq "results file landed next to the sentinel" \
    "$([ -s "$fake/results/results_60.csv" ] && echo yes)" "yes"

# The real repo root must not have gained a results/ dir from this run
# (the suite's own default output dir is inside its workdir).
if [ ! -d "$repo_root/results" ]; then
    ok "no results/ dir was created in the project root"
fi
else
    ok "nested run: skipping isolation regression (depth ${TABMINI_SCRIPTS_TEST_DEPTH})"
fi

# ---------------------------------------------------------------------------
echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] || exit 1
exit 0
