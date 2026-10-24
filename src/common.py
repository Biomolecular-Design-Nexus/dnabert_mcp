"""Shared runtime, path, and validation helpers for the MCP server."""

import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{8}$")


def configured_output_roots(default_roots=None):
    """Return canonical output roots, honoring DNABERT_MCP_OUTPUT_ROOTS."""
    raw = os.environ.get("DNABERT_MCP_OUTPUT_ROOTS", "")
    candidates = [item for item in raw.split(os.pathsep) if item]
    if not candidates:
        defaults = [PROJECT_ROOT] + list(default_roots or [])
        candidates = [str(path) for path in defaults]
    roots = []
    for candidate in candidates:
        resolved = Path(candidate).expanduser().resolve(strict=False)
        if resolved not in roots:
            roots.append(resolved)
    return roots


def _is_relative_to(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_job_id(job_id):
    """Reject path-like job identifiers."""
    if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("Invalid job_id: expected an 8-character lowercase hex ID")
    return job_id


def validate_output_directory(path, roots=None, must_be_new=True):
    """Validate containment and reject non-empty output directories."""
    resolved = Path(path).expanduser().resolve(strict=False)
    allowed_roots = roots or configured_output_roots()
    if not any(_is_relative_to(resolved, root) for root in allowed_roots):
        raise ValueError(
            f"Output path is outside configured roots: {resolved}"
        )
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"Output path is not a directory: {resolved}")
        if must_be_new:
            raise ValueError(f"Output directory already exists: {resolved}")
    return resolved


def resolve_py36_interpreter():
    """Resolve the legacy DNABERT interpreter without invoking a shell."""
    configured = os.environ.get("DNABERT_MCP_PY36")
    candidate = Path(configured) if configured else PROJECT_ROOT / "env_py36/bin/python"
    candidate = candidate.expanduser().resolve(strict=False)
    if not candidate.is_file() or not os.access(str(candidate), os.X_OK):
        raise RuntimeError(f"DNABERT Python interpreter not found: {candidate}")
    return candidate


def resolve_sync_bridge():
    """Return the absolute JSON bridge script path."""
    path = PROJECT_ROOT / "scripts/mcp_sync_bridge.py"
    if not path.is_file():
        raise RuntimeError(f"Sync bridge not found: {path}")
    return path
