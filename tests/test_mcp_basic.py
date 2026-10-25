#!/usr/bin/env python3
"""Basic model-free checks for the MCP server and embedding modules."""

import asyncio
import os
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def test_mcp_server():
    """Load the server in-process and verify tool discovery."""
    print("Testing MCP server tool discovery...")
    try:
        import server

        tools = asyncio.run(server.mcp.get_tools())
        print(f"Discovered {len(tools)} tools")
        return bool(tools)
    except Exception as exc:
        print(f"Error testing MCP server: {exc}")
        return False


def test_script_imports():
    """Compile both embedding modules without loading a model."""
    print("\nTesting script syntax...")
    try:
        import py_compile

        for relative in (
            "scripts/dna_sequence_embedding.py",
            "scripts/dna_embedding_v2.py",
        ):
            py_compile.compile(str(PROJECT_ROOT / relative), doraise=True)
        return True
    except Exception as exc:
        print(f"Error compiling scripts: {exc}")
        return False


def test_job_manager():
    """Verify the job manager can list jobs."""
    print("\nTesting job manager...")
    try:
        from jobs.manager import job_manager

        result = job_manager.list_jobs()
        print(f"Jobs directory: {job_manager.jobs_dir}")
        return result.get("status") == "success"
    except Exception as exc:
        print(f"Error testing job manager: {exc}")
        return False


def main():
    print("=== MCP Server Basic Test ===\n")
    results = [test_mcp_server(), test_script_imports(), test_job_manager()]
    print(f"\n=== Test Results ===\nPassed: {sum(results)}/{len(results)}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="dnabert-mcp-basic-tests-") as temp_dir:
        os.environ.setdefault("DNABERT_MCP_JOBS_DIR", str(Path(temp_dir) / "jobs"))
        raise SystemExit(main())
