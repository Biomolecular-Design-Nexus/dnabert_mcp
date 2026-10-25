#!/usr/bin/env python3
"""Test MCP server functions directly from any working directory."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def test_server_import():
    """Import the server and verify the public tool registry."""
    print("Testing server import...")
    try:
        import server

        tools = asyncio.run(server.mcp.get_tools())
        expected_tools = {
            "extract_dna_embeddings",
            "extract_dna_embeddings_v2",
            "submit_dna_embeddings",
            "submit_dna_embeddings_v2",
            "get_job_status",
            "get_job_result",
            "list_jobs",
        }
        missing = sorted(expected_tools - set(tools))
        if missing:
            print(f"  Missing tools: {missing}")
            return False
        print(f"  Registered tools: {len(tools)}")
        return True
    except Exception as exc:
        print(f"Error importing server: {exc}")
        return False


def test_job_manager():
    """Verify the job manager can list jobs."""
    print("\nTesting job manager...")
    try:
        from jobs.manager import job_manager

        result = job_manager.list_jobs()
        if result.get("status") == "success":
            print(f"Jobs directory: {job_manager.jobs_dir}")
            return True
        print(f"Job manager error: {result}")
        return False
    except Exception as exc:
        print(f"Error testing job manager: {exc}")
        return False


def test_script_paths():
    """Verify the embedding entry scripts are present."""
    print("\nTesting script paths...")
    expected_scripts = [
        "dna_sequence_embedding.py",
        "dna_embedding_v2.py",
    ]
    missing = [
        name for name in expected_scripts if not (PROJECT_ROOT / "scripts" / name).is_file()
    ]
    if missing:
        print(f"Missing scripts: {missing}")
        return False
    print(f"Scripts found: {len(expected_scripts)}/{len(expected_scripts)}")
    return True


def test_configs():
    """Verify the checked-in configuration parses as JSON."""
    print("\nTesting configuration files...")
    config_file = PROJECT_ROOT / "configs/dna_embedding_config.json"
    try:
        config = json.loads(config_file.read_text())
    except Exception as exc:
        print(f"Error loading config: {exc}")
        return False
    print(f"Config keys: {list(config)}")
    return True


def main():
    print("=== MCP Server Function Tests ===\n")
    tests = [test_server_import, test_job_manager, test_script_paths, test_configs]
    results = [test() for test in tests]
    print(f"\n=== Test Results ===\nPassed: {sum(results)}/{len(results)}")
    if all(results):
        print("Server functions are working properly.")
        return 0
    print("Critical issues found.")
    return 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="dnabert-mcp-server-tests-") as temp_dir:
        os.environ.setdefault("DNABERT_MCP_JOBS_DIR", str(Path(temp_dir) / "jobs"))
        raise SystemExit(main())
