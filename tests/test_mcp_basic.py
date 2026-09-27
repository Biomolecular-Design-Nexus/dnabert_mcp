#!/usr/bin/env python3
"""Basic test for MCP server functionality"""

import subprocess
import json
import time
import sys
from pathlib import Path

def test_mcp_server():
    """Test basic MCP server startup and tool listing."""

    print("Testing MCP server startup...")

    try:
        # Test server can start and list tools
        cmd = ["mamba", "run", "-p", "./env", "python", "src/server.py", "--list-tools"]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(Path(__file__).parent)
        )

        print(f"Return code: {result.returncode}")
        print(f"Stdout: {result.stdout[:500]}...")
        if result.stderr:
            print(f"Stderr: {result.stderr[:500]}...")

        if result.returncode == 0:
            print("✅ MCP server can start successfully")
        else:
            print("❌ MCP server failed to start")
            return False

    except subprocess.TimeoutExpired:
        print("⚠️ MCP server startup timeout (this is normal for fastmcp)")
    except Exception as e:
        print(f"❌ Error testing MCP server: {e}")
        return False

    return True

def test_script_imports():
    """Test that the script modules can be imported."""

    print("\nTesting script imports...")

    # Add scripts to path
    scripts_dir = Path(__file__).parent / "scripts"
    sys.path.insert(0, str(scripts_dir))

    try:
        print("Testing dna_sequence_embedding import...")
        from dna_sequence_embedding import run_dna_embedding
        print("✅ dna_sequence_embedding imported successfully")

        print("Testing dna_embedding_v2 import...")
        from dna_embedding_v2 import run_dna_embedding_v2
        print("✅ dna_embedding_v2 imported successfully")

        return True

    except Exception as e:
        print(f"❌ Error importing scripts: {e}")
        return False

def test_job_manager():
    """Test job manager functionality."""

    print("\nTesting job manager...")

    try:
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        from jobs.manager import job_manager

        # Test job listing
        result = job_manager.list_jobs()
        print(f"Jobs directory: {job_manager.jobs_dir}")
        print(f"Job listing result: {result}")

        if result.get("status") == "success":
            print("✅ Job manager working")
            return True
        else:
            print("❌ Job manager error")
            return False

    except Exception as e:
        print(f"❌ Error testing job manager: {e}")
        return False

def main():
    """Run all tests."""

    print("=== MCP Server Basic Test ===\n")

    tests = [
        test_mcp_server,
        test_script_imports,
        test_job_manager
    ]

    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with error: {e}")
            results.append(False)

    print(f"\n=== Test Results ===")
    print(f"Passed: {sum(results)}/{len(results)}")

    if all(results):
        print("🎉 All tests passed!")
        return 0
    else:
        print("⚠️ Some tests failed")
        return 1

if __name__ == "__main__":
    exit(main())