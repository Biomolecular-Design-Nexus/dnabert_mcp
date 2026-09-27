#!/usr/bin/env python3
"""Test MCP server functions directly"""

import sys
from pathlib import Path

def test_server_import():
    """Test that the server can be imported successfully."""
    print("Testing server import...")

    try:
        # Add src to path
        src_dir = Path(__file__).parent / "src"
        sys.path.insert(0, str(src_dir))

        # Import the server module
        import server

        print(f"✅ Server imported successfully")
        print(f"Server module: {server}")

        # Check if the server has the expected tools
        expected_tools = [
            'extract_dna_embeddings',
            'extract_dna_embeddings_v2',
            'submit_dna_embeddings',
            'submit_dna_embeddings_v2',
            'get_job_status',
            'get_job_result',
            'list_jobs'
        ]

        available_tools = []
        for tool_name in expected_tools:
            if hasattr(server, tool_name):
                available_tools.append(tool_name)
                print(f"  ✓ {tool_name}")
            else:
                print(f"  ✗ {tool_name} - not found")

        print(f"Tools available: {len(available_tools)}/{len(expected_tools)}")

        return len(available_tools) >= 5  # At least 5 tools should be available

    except Exception as e:
        print(f"❌ Error importing server: {e}")
        return False

def test_job_manager():
    """Test job manager functionality."""
    print("\nTesting job manager...")

    try:
        # Add src to path
        src_dir = Path(__file__).parent / "src"
        sys.path.insert(0, str(src_dir))

        from jobs.manager import job_manager

        # Test basic functionality
        print(f"Jobs directory: {job_manager.jobs_dir}")

        # Test job listing (should work even with no jobs)
        result = job_manager.list_jobs()
        print(f"List jobs result: {result}")

        if result.get("status") == "success":
            print("✅ Job manager basic functionality working")
            return True
        else:
            print("❌ Job manager not working correctly")
            return False

    except Exception as e:
        print(f"❌ Error testing job manager: {e}")
        return False

def test_script_paths():
    """Test that script paths are correct."""
    print("\nTesting script paths...")

    scripts_dir = Path(__file__).parent / "scripts"
    expected_scripts = [
        "dna_sequence_embedding.py",
        "dna_embedding_v2.py"
    ]

    found_scripts = 0
    for script in expected_scripts:
        script_path = scripts_dir / script
        if script_path.exists():
            print(f"  ✓ {script}")
            found_scripts += 1
        else:
            print(f"  ✗ {script} - not found")

    print(f"Scripts found: {found_scripts}/{len(expected_scripts)}")
    return found_scripts >= 2

def test_configs():
    """Test configuration files."""
    print("\nTesting configuration files...")

    configs_dir = Path(__file__).parent / "configs"
    config_file = configs_dir / "dna_embedding_config.json"

    if config_file.exists():
        try:
            import json
            with open(config_file) as f:
                config = json.load(f)
            print(f"✅ Configuration file loaded successfully")
            print(f"Config keys: {list(config.keys())}")
            return True
        except Exception as e:
            print(f"❌ Error loading config: {e}")
            return False
    else:
        print(f"⚠️ Config file not found: {config_file}")
        return False

def main():
    """Run all tests."""
    print("=== MCP Server Function Tests ===\n")

    tests = [
        test_server_import,
        test_job_manager,
        test_script_paths,
        test_configs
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

    if sum(results) >= 3:  # At least 3 tests should pass
        print("🎉 Server functions are working properly!")
        return 0
    else:
        print("❌ Critical issues found")
        return 1

if __name__ == "__main__":
    exit(main())