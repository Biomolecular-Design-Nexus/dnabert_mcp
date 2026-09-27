#!/usr/bin/env python3
"""
Validate MCP Functionality - Independent validation
"""

import sys
import json
import subprocess
from pathlib import Path

def test_server_startup():
    """Test that the server can start via fastmcp"""
    print("🔧 Testing server startup...")

    try:
        # Test that server file can be imported
        result = subprocess.run([
            sys.executable, "-c",
            "from src.server import mcp; import asyncio; print('Tools:', len(asyncio.run(mcp.get_tools())))"
        ], capture_output=True, text=True, timeout=30, cwd=Path.cwd())

        if result.returncode == 0:
            print(f"✅ Server imports and lists tools: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ Server import failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"❌ Server test failed: {e}")
        return False

def test_job_manager():
    """Test job manager functionality"""
    print("📋 Testing job manager...")

    try:
        result = subprocess.run([
            sys.executable, "-c",
            """
import sys
sys.path.insert(0, 'src')
from jobs.manager import job_manager
jobs = job_manager.list_jobs()
print(f"Jobs: {jobs}")
"""
        ], capture_output=True, text=True, timeout=10, cwd=Path.cwd())

        if result.returncode == 0:
            print(f"✅ Job manager works: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ Job manager failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"❌ Job manager test failed: {e}")
        return False

def test_script_execution():
    """Test that the underlying scripts work (syntax check only)"""
    print("⚡ Testing script syntax...")

    try:
        # Test script syntax compilation only (no torch required)
        result = subprocess.run([
            sys.executable, "-m", "py_compile", "scripts/dna_embedding_v2.py"
        ], capture_output=True, text=True, timeout=10, cwd=Path.cwd())

        if result.returncode == 0:
            print(f"✅ Script syntax is valid")
            return True
        else:
            print(f"❌ Script syntax error: {result.stderr}")
            return False

    except Exception as e:
        print(f"❌ Script test failed: {e}")
        return False

def test_claude_connection():
    """Test Claude MCP connection"""
    print("🔗 Testing Claude MCP connection...")

    try:
        result = subprocess.run([
            "claude", "mcp", "list"
        ], capture_output=True, text=True, timeout=15)

        output = result.stdout
        if "DNABERT" in output and "Connected" in output:
            print("✅ DNABERT MCP server is connected to Claude")
            return True
        elif "DNABERT" in output:
            print("⚠️ DNABERT MCP server is registered but may have connection issues")
            print(f"Output: {output}")
            return False
        else:
            print("❌ DNABERT MCP server not found in Claude registration")
            return False

    except Exception as e:
        print(f"❌ Claude connection test failed: {e}")
        return False

def test_fastmcp_dev():
    """Test fastmcp dev mode startup"""
    print("🚀 Testing fastmcp dev mode...")

    try:
        # Use timeout to test startup and then kill
        result = subprocess.run([
            "timeout", "10s", "fastmcp", "dev", "src/server.py"
        ], capture_output=True, text=True, cwd=Path.cwd())

        # Timeout is expected, check if we got startup logs
        output = result.stderr + result.stdout
        if "Starting MCP inspector" in output or "server started" in output.lower():
            print("✅ FastMCP dev mode starts successfully")
            return True
        elif result.returncode == 124:  # timeout exit code
            print("✅ FastMCP dev mode started (timeout as expected)")
            return True
        else:
            print(f"❌ FastMCP dev mode failed: {output}")
            return False

    except Exception as e:
        print(f"❌ FastMCP test failed: {e}")
        return False

def main():
    """Run all validation tests"""
    print("🧪 DNABERT MCP Validation Suite")
    print("=" * 50)

    # Check we're in the right directory
    if not Path("src/server.py").exists():
        print("❌ Please run from the MCP root directory (should contain src/server.py)")
        return False

    tests = [
        ("Server Startup", test_server_startup),
        ("Job Manager", test_job_manager),
        ("Script Syntax", test_script_execution),
        ("Claude Connection", test_claude_connection),
        ("FastMCP Dev", test_fastmcp_dev)
    ]

    results = {}

    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        results[test_name] = test_func()

    # Summary
    print(f"\n{'='*50}")
    print("📊 VALIDATION RESULTS")
    print(f"{'='*50}")

    passed = sum(1 for result in results.values() if result)
    total = len(results)

    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:20} : {status}")

    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")

    if passed == total:
        print("🎉 All validation tests passed! MCP server is functional.")
        return True
    else:
        print("⚠️ Some validation tests failed. Check issues above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)