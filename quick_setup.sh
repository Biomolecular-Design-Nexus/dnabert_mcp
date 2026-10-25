#!/usr/bin/env bash
# Reproducible setup for the DNABERT MCP environments.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd -P)"
cd "$ROOT"

DNABERT_REPO_URL="${DNABERT_REPO_URL:-https://github.com/jerryji1993/DNABERT.git}"
DNABERT_COMMIT="${DNABERT_COMMIT:-b6da04ec9a7d4e53efe5b33a6ce1a21c0e7ac413}"

echo "Setting up DNABERT MCP in $ROOT"

if command -v mamba >/dev/null 2>&1; then
    MANAGER=(mamba)
elif command -v conda >/dev/null 2>&1; then
    MANAGER=(conda)
else
    MANAGER=()
fi

if [ -x "$ROOT/env/bin/python" ]; then
    echo "Reusing Python 3.10 environment"
elif [ "${#MANAGER[@]}" -gt 0 ]; then
    "${MANAGER[@]}" create -p "$ROOT/env" python=3.10 -y
else
    echo "Neither mamba nor conda found; creating a Python 3.10 venv" >&2
    python3 -m venv "$ROOT/env"
fi

if [ -x "$ROOT/env_py36/bin/python" ]; then
    echo "Reusing Python 3.6 environment"
elif [ "${#MANAGER[@]}" -gt 0 ]; then
    "${MANAGER[@]}" create -p "$ROOT/env_py36" python=3.6.15 -y
else
    echo "Python 3.6 requires mamba or conda" >&2
    exit 1
fi

if [ ! -d "$ROOT/repo/DNABERT" ]; then
    mkdir -p "$ROOT/repo"
    git clone "$DNABERT_REPO_URL" "$ROOT/repo/DNABERT"
fi
git -C repo/DNABERT checkout "$DNABERT_COMMIT"

DNABERT_PATCHES=(
  "$ROOT/patches/dnabert-usecase-fixes.patch"
  "$ROOT/patches/dnabert-p2-fixes.patch"
  "$ROOT/patches/dnabert-maxsteps-fix.patch"
)
for DNABERT_PATCH in "${DNABERT_PATCHES[@]}"; do
    if git -C repo/DNABERT apply --reverse --check "$DNABERT_PATCH" >/dev/null 2>&1; then
        echo "DNABERT patch already applied: $(basename "$DNABERT_PATCH")"
    elif git -C repo/DNABERT apply --check "$DNABERT_PATCH" >/dev/null 2>&1; then
        git -C repo/DNABERT apply "$DNABERT_PATCH"
        echo "Applied DNABERT patch: $(basename "$DNABERT_PATCH")"
    else
        echo "DNABERT patch cannot be applied or reversed: $DNABERT_PATCH" >&2
        exit 1
    fi
done

"$ROOT/env/bin/pip" install --requirement "$ROOT/requirements-main.txt"
"$ROOT/env_py36/bin/pip" install --requirement "$ROOT/requirements-py36.txt"
"$ROOT/env_py36/bin/pip" install --editable "$ROOT/repo/DNABERT"

"$ROOT/env/bin/pip" check
"$ROOT/env_py36/bin/pip" check

echo "Setup complete for DNABERT MCP"
echo "MCP environment: $ROOT/env"
echo "DNABERT environment: $ROOT/env_py36"
