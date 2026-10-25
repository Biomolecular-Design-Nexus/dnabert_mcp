#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
MAIN_PY="${DNABERT_MCP_MAIN_PYTHON:-$ROOT/env/bin/python}"
PY36="${DNABERT_MCP_PY36:-$ROOT/env_py36/bin/python}"

"$MAIN_PY" "$ROOT/tests/regressions/test_fix_main.py"
"$MAIN_PY" "$ROOT/tests/regressions/test_fix_docs.py"
"$MAIN_PY" "$ROOT/tests/regressions/test_fix_placeholder_tools.py"
"$MAIN_PY" "$ROOT/tests/regressions/test_fix_install.py"
"$PY36" "$ROOT/tests/regressions/test_fix_embedding.py"
"$PY36" "$ROOT/tests/regressions/test_fix_provenance.py"
"$PY36" "$ROOT/tests/regressions/test_fix_usecases.py"
"$PY36" "$ROOT/tests/regressions/test_fix_cycle3_p2.py"
"$PY36" "$ROOT/tests/regressions/test_fix_max_steps.py"
"$PY36" "$ROOT/tests/regressions/test_fix_download.py"
