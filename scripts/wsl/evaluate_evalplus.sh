#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: evaluate_evalplus.sh <dataset> <samples.jsonl> [parallel]" >&2
    exit 2
fi

DATASET="$1"
SAMPLES="$2"
PARALLEL="${3:-4}"

if [[ ! -f "$SAMPLES" ]]; then
    echo "Samples file not found: $SAMPLES" >&2
    exit 4
fi

# Use the verified research environment by default.
EVALPLUS_ENV="${EVALPLUS_ENV:-/home/mehmet/evalplus-env}"

if [[ ! -x "$EVALPLUS_ENV/bin/evalplus.evaluate" ]]; then
    echo "EvalPlus executable not found: $EVALPLUS_ENV/bin/evalplus.evaluate" >&2
    exit 3
fi

echo "EvalPlus environment: $EVALPLUS_ENV"
echo "Python: $("$EVALPLUS_ENV/bin/python" --version)"
echo "EvalPlus: $("$EVALPLUS_ENV/bin/python" -m pip show evalplus | grep '^Version:')"

exec "$EVALPLUS_ENV/bin/evalplus.evaluate" \
    "$DATASET" \
    --samples "$SAMPLES" \
    --parallel "$PARALLEL" \
    --test_details