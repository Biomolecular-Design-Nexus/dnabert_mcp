"""Shared Python 3.6-compatible helpers for the DNABERT use-case wrappers."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DNABERT_ROOT = PROJECT_ROOT / "repo" / "DNABERT"


def python_command(relative_script, arguments):
    """Build an absolute-interpreter command for a project script."""
    command = [
        str(Path(sys.executable).resolve()),
        str((PROJECT_ROOT / relative_script).resolve()),
    ]
    command.extend(str(argument) for argument in arguments)
    return command


def run_command(command, cwd=None, timeout=None):
    """Run a child process with flags supported by Python 3.6."""
    return subprocess.run(
        command,
        cwd=str(Path(cwd).resolve()) if cwd is not None else str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=timeout,
    )
