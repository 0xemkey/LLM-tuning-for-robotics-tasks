#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/environment/wsl"
mkdir -p "$OUT"

# Explicitly select the EvalPlus environment used for research.
EVALPLUS_ENV="${EVALPLUS_ENV:-/home/mehmet/evalplus-env}"

if [[ ! -x "$EVALPLUS_ENV/bin/python" ]]; then
    echo "Python not found in selected environment: $EVALPLUS_ENV" >&2
    exit 3
fi

if [[ ! -x "$EVALPLUS_ENV/bin/evalplus.evaluate" ]]; then
    echo "EvalPlus executable not found: $EVALPLUS_ENV/bin/evalplus.evaluate" >&2
    exit 4
fi

mapfile -t candidates < <(
    find /home/mehmet -maxdepth 5 -type f \
        -path '*/bin/evalplus.evaluate' \
        -printf '%h\n' 2>/dev/null |
    sed 's#/bin$##' |
    sort -u
)

{
    echo "Capture timestamp: $(date --iso-8601=seconds)"
    echo "WSL distro: $(. /etc/os-release && echo "$PRETTY_NAME")"
    echo "Kernel: $(uname -a)"
    echo "System Python: $(python3 --version 2>&1 || true)"
    echo
    echo "Selected EvalPlus environment: $EVALPLUS_ENV"
    echo "EvalPlus candidates found: ${#candidates[@]}"

    for envdir in "${candidates[@]}"; do
        echo
        echo "--- $envdir ---"
        "$envdir/bin/python" --version 2>&1 || true
        "$envdir/bin/python" -m pip show evalplus 2>&1 |
            grep -E '^(Name|Version|Location):' || true
    done
} > "$OUT/evalplus_env_discovery.txt"

"$EVALPLUS_ENV/bin/python" -m pip freeze \
    > "$OUT/requirements-evalplus.txt"

printf '%s\n' "$EVALPLUS_ENV" \
    > "$OUT/evalplus_env_path.txt"

echo "Selected EvalPlus environment captured: $EVALPLUS_ENV"
echo "Requirements: $OUT/requirements-evalplus.txt"