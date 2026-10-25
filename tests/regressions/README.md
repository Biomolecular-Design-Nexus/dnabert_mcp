# DNABERT MCP Audit Regressions

These tests cover the P0/P1 defects from the first DNABERT MCP audit and the
cycle-2 use-case defects `BUG-DNABERT-021..026`.

Run with the documented project environments:

```bash
tests/regressions/run_all.sh
```

Override interpreter paths when the environments live outside the repository:

```bash
DNABERT_MCP_MAIN_PYTHON=/path/to/env/bin/python \
DNABERT_MCP_PY36=/path/to/env_py36/bin/python \
tests/regressions/run_all.sh
```

The suites use temporary directories and stub models for fast deterministic
coverage. `test_fix_usecases.py` also verifies the pinned DNABERT patch and the
Python 3.6-compatible wrapper contract. Real-model checks are recorded under the
audit evidence directory.
