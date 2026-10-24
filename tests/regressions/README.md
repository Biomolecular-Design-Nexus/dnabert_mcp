# Round 1 Audit Regressions

These tests cover the P0/P1 defects from the first DNABERT MCP audit.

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
coverage. Real-model checks are recorded under the audit evidence directory.
