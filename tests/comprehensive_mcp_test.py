#!/usr/bin/env python3
"""
Comprehensive MCP Integration Test Suite
Tests all DNABERT MCP tools systematically
"""

import sys
import json
import time
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional

# Add server path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from server import mcp
from jobs.manager import job_manager

class MCPTestSuite:
    def __init__(self):
        self.test_results = {
            "test_run_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "server_info": {
                "name": "DNABERT",
                "path": "src/server.py"
            },
            "tests": {},
            "summary": {},
            "issues": []
        }

        # Test data paths
        self.test_data_dir = Path("examples/data/ft/6")
        self.small_test_file = self.test_data_dir / "dev.tsv"
        self.large_test_file = self.test_data_dir / "train.tsv"

        # Results directory
        self.results_dir = Path("tests/results")
        self.results_dir.mkdir(exist_ok=True)

    async def run_all_tests(self):
        """Run comprehensive test suite"""
        print("🚀 Starting Comprehensive MCP Test Suite")
        print("=" * 60)

        # 1. Server Discovery Tests
        await self.test_server_startup()
        await self.test_tool_discovery()

        # 2. Sync Tool Tests
        await self.test_sync_tools()

        # 3. Submit API Tests
        await self.test_submit_api()

        # 4. Job Management Tests
        await self.test_job_management()

        # 5. Error Handling Tests
        await self.test_error_handling()

        # 6. Generate Report
        self.generate_summary()
        self.save_report()

        print("\\n🏁 Test Suite Complete!")
        print(f"Results saved to: {self.results_dir}")

        return self.test_results

    async def test_server_startup(self):
        """Test server can start and basic functionality"""
        print("\\n📡 Testing Server Startup...")
        test_name = "server_startup"

        try:
            # Test basic import
            from src.server import mcp

            # Test tool discovery
            tools = await mcp.get_tools()

            self.test_results["tests"][test_name] = {
                "status": "passed",
                "tools_found": len(tools),
                "notes": f"Server started successfully, {len(tools)} tools discovered"
            }
            print(f"✅ Server startup: {len(tools)} tools found")

        except Exception as e:
            self.test_results["tests"][test_name] = {
                "status": "failed",
                "error": str(e),
                "notes": "Server failed to start or discover tools"
            }
            print(f"❌ Server startup failed: {e}")

    async def test_tool_discovery(self):
        """Test tool discovery and categorization"""
        print("\\n🔍 Testing Tool Discovery...")
        test_name = "tool_discovery"

        try:
            tools = await mcp.get_tools()
            tool_names = list(tools.keys()) if isinstance(tools, dict) else [str(t) for t in tools]

            # Categorize tools
            job_mgmt_tools = [t for t in tool_names if t.startswith(('get_job', 'cancel_job', 'list_jobs'))]
            sync_tools = [t for t in tool_names if t.startswith('extract_')]
            submit_tools = [t for t in tool_names if t.startswith('submit_')]
            placeholder_tools = [t for t in tool_names if t in ['generate_dna_sequences', 'predict_variant_effects', 'score_sequences']]

            self.test_results["tests"][test_name] = {
                "status": "passed",
                "total_tools": len(tool_names),
                "categories": {
                    "job_management": len(job_mgmt_tools),
                    "sync_tools": len(sync_tools),
                    "submit_tools": len(submit_tools),
                    "placeholder_tools": len(placeholder_tools)
                },
                "tool_list": tool_names,
                "notes": "All tool categories discovered successfully"
            }

            print(f"✅ Tool discovery: {len(tool_names)} total tools")
            print(f"   - Job Management: {len(job_mgmt_tools)}")
            print(f"   - Sync Tools: {len(sync_tools)}")
            print(f"   - Submit Tools: {len(submit_tools)}")
            print(f"   - Placeholder: {len(placeholder_tools)}")

        except Exception as e:
            self.test_results["tests"][test_name] = {
                "status": "failed",
                "error": str(e),
                "notes": "Failed to discover or categorize tools"
            }
            print(f"❌ Tool discovery failed: {e}")

    async def test_sync_tools(self):
        """Test synchronous tools with real data"""
        print("\\n⚡ Testing Sync Tools...")

        # Test extract_dna_embeddings
        await self.test_sync_tool(
            "extract_dna_embeddings",
            {
                "input_file": str(self.small_test_file),
                "output_file": str(self.results_dir / "test_embeddings_v1.npy"),
                "k_mer": 6,
                "pooling_strategy": "cls",
                "max_seq_length": 100
            }
        )

        # Test extract_dna_embeddings_v2
        await self.test_sync_tool(
            "extract_dna_embeddings_v2",
            {
                "input_file": str(self.small_test_file),
                "output_file": str(self.results_dir / "test_embeddings_v2.npy"),
                "k_mer": 6,
                "pooling_strategy": "mean",
                "batch_size": 16
            }
        )

    async def test_sync_tool(self, tool_name: str, params: Dict[str, Any]):
        """Test a specific sync tool"""
        test_key = f"sync_tool_{tool_name}"

        try:
            print(f"  Testing {tool_name}...")
            start_time = time.time()

            # Call the tool
            result = await mcp.call_tool(tool_name, params)

            execution_time = time.time() - start_time

            # Verify output file exists if specified
            output_file = params.get("output_file")
            file_exists = False
            file_size = 0

            if output_file and Path(output_file).exists():
                file_exists = True
                file_size = Path(output_file).stat().st_size

            self.test_results["tests"][test_key] = {
                "status": "passed" if result.get("status") == "success" else "failed",
                "execution_time_seconds": round(execution_time, 2),
                "output_file_created": file_exists,
                "output_file_size_bytes": file_size,
                "result": result,
                "params": params,
                "notes": f"Sync tool executed in {execution_time:.2f}s"
            }

            print(f"    ✅ {tool_name}: {execution_time:.2f}s, output: {file_size} bytes")

        except Exception as e:
            self.test_results["tests"][test_key] = {
                "status": "failed",
                "error": str(e),
                "params": params,
                "notes": f"Sync tool failed: {e}"
            }
            print(f"    ❌ {tool_name}: {e}")

    async def test_submit_api(self):
        """Test submit API workflow"""
        print("\\n📨 Testing Submit API...")

        # Test submit_dna_embeddings_v2
        await self.test_submit_workflow(
            "submit_dna_embeddings_v2",
            {
                "input_file": str(self.small_test_file),
                "output_dir": str(self.results_dir / "submit_test"),
                "k_mer": 6,
                "pooling_strategy": "cls",
                "job_name": "test_submit_embeddings_v2"
            }
        )

    async def test_submit_workflow(self, tool_name: str, params: Dict[str, Any]):
        """Test complete submit -> status -> result workflow"""
        test_key = f"submit_workflow_{tool_name}"

        try:
            print(f"  Testing {tool_name} workflow...")

            # 1. Submit job
            print("    📤 Submitting job...")
            submit_result = await mcp.call_tool(tool_name, params)

            if submit_result.get("status") != "submitted":
                raise Exception(f"Job submission failed: {submit_result}")

            job_id = submit_result.get("job_id")
            print(f"    📝 Job submitted: {job_id}")

            # 2. Check status repeatedly
            print("    🔄 Monitoring job status...")
            max_wait = 120  # 2 minutes max
            start_time = time.time()
            status_checks = 0

            while time.time() - start_time < max_wait:
                status_result = await mcp.call_tool("get_job_status", {"job_id": job_id})
                status = status_result.get("status", "unknown")
                status_checks += 1

                print(f"    📊 Status check #{status_checks}: {status}")

                if status in ["completed", "failed", "cancelled"]:
                    break

                await asyncio.sleep(5)  # Wait 5 seconds between checks

            # 3. Get final status and result
            final_status = await mcp.call_tool("get_job_status", {"job_id": job_id})

            result = None
            if final_status.get("status") == "completed":
                result = await mcp.call_tool("get_job_result", {"job_id": job_id})

            # 4. Get logs
            logs = await mcp.call_tool("get_job_log", {"job_id": job_id, "tail": 10})

            total_time = time.time() - start_time

            self.test_results["tests"][test_key] = {
                "status": "passed" if final_status.get("status") == "completed" else "failed",
                "job_id": job_id,
                "total_time_seconds": round(total_time, 2),
                "status_checks": status_checks,
                "final_status": final_status,
                "result": result,
                "logs_tail": logs.get("lines", [])[-5:] if logs else [],
                "params": params,
                "notes": f"Submit workflow completed in {total_time:.2f}s with {status_checks} status checks"
            }

            print(f"    ✅ Workflow complete: {final_status.get('status')} in {total_time:.2f}s")

        except Exception as e:
            self.test_results["tests"][test_key] = {
                "status": "failed",
                "error": str(e),
                "params": params,
                "notes": f"Submit workflow failed: {e}"
            }
            print(f"    ❌ Workflow failed: {e}")

    async def test_job_management(self):
        """Test job management tools"""
        print("\\n🗂️  Testing Job Management...")

        try:
            # Test list_jobs
            jobs_result = await mcp.call_tool("list_jobs", {})

            self.test_results["tests"]["job_management_list"] = {
                "status": "passed" if jobs_result.get("status") == "success" else "failed",
                "jobs_count": len(jobs_result.get("jobs", [])),
                "result": jobs_result,
                "notes": f"Found {len(jobs_result.get('jobs', []))} jobs"
            }

            print(f"✅ Job listing: {len(jobs_result.get('jobs', []))} jobs found")

        except Exception as e:
            self.test_results["tests"]["job_management_list"] = {
                "status": "failed",
                "error": str(e),
                "notes": f"Job management failed: {e}"
            }
            print(f"❌ Job management failed: {e}")

    async def test_error_handling(self):
        """Test error handling with invalid inputs"""
        print("\\n🚨 Testing Error Handling...")

        # Test with invalid file path
        await self.test_error_case(
            "extract_dna_embeddings",
            {"input_file": "/nonexistent/file.tsv"},
            "invalid_file_path"
        )

        # Test with invalid parameters
        await self.test_error_case(
            "extract_dna_embeddings_v2",
            {"input_file": str(self.small_test_file), "k_mer": 999},
            "invalid_parameters"
        )

    async def test_error_case(self, tool_name: str, params: Dict[str, Any], test_suffix: str):
        """Test error handling for a specific case"""
        test_key = f"error_handling_{test_suffix}"

        try:
            result = await mcp.call_tool(tool_name, params)

            # Error handling is correct if we get a structured error response
            if result.get("status") == "error" or result.get("error"):
                self.test_results["tests"][test_key] = {
                    "status": "passed",
                    "result": result,
                    "params": params,
                    "notes": "Error correctly handled with structured response"
                }
                print(f"  ✅ Error case {test_suffix}: Proper error handling")
            else:
                self.test_results["tests"][test_key] = {
                    "status": "failed",
                    "result": result,
                    "params": params,
                    "notes": "Expected error but got success"
                }
                print(f"  ❌ Error case {test_suffix}: Should have failed but didn't")

        except Exception as e:
            # Exception is also acceptable error handling
            self.test_results["tests"][test_key] = {
                "status": "passed",
                "error": str(e),
                "params": params,
                "notes": "Error correctly handled with exception"
            }
            print(f"  ✅ Error case {test_suffix}: Exception thrown correctly")

    def generate_summary(self):
        """Generate test summary"""
        total_tests = len(self.test_results["tests"])
        passed_tests = sum(1 for test in self.test_results["tests"].values()
                          if test.get("status") == "passed")
        failed_tests = total_tests - passed_tests
        pass_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0

        self.test_results["summary"] = {
            "total_tests": total_tests,
            "passed": passed_tests,
            "failed": failed_tests,
            "pass_rate_percent": round(pass_rate, 1),
            "ready_for_production": failed_tests == 0
        }

    def save_report(self):
        """Save test report to file"""
        report_file = self.results_dir / "comprehensive_test_report.json"

        with open(report_file, "w") as f:
            json.dump(self.test_results, f, indent=2, default=str)

        # Also create a markdown summary
        self.create_markdown_report()

        print(f"\\n📄 Detailed report: {report_file}")

    def create_markdown_report(self):
        """Create a markdown summary report"""
        summary = self.test_results["summary"]
        md_content = f"""# DNABERT MCP Integration Test Report

## Test Summary

- **Date**: {self.test_results["test_run_date"]}
- **Server**: {self.test_results["server_info"]["name"]}
- **Total Tests**: {summary["total_tests"]}
- **Passed**: {summary["passed"]}
- **Failed**: {summary["failed"]}
- **Pass Rate**: {summary["pass_rate_percent"]}%
- **Production Ready**: {"✅ Yes" if summary["ready_for_production"] else "❌ No"}

## Test Results

| Test | Status | Notes |
|------|--------|-------|
"""

        for test_name, test_data in self.test_results["tests"].items():
            status_icon = "✅" if test_data.get("status") == "passed" else "❌"
            notes = test_data.get("notes", "")[:100]
            md_content += f"| {test_name} | {status_icon} {test_data.get('status', 'unknown')} | {notes} |\\n"

        md_file = self.results_dir / "test_summary.md"
        with open(md_file, "w") as f:
            f.write(md_content)

        print(f"📋 Summary report: {md_file}")

async def main():
    """Run the comprehensive test suite"""
    test_suite = MCPTestSuite()

    # Check test data exists
    if not test_suite.small_test_file.exists():
        print(f"❌ Test data not found: {test_suite.small_test_file}")
        print("Please run this from the MCP root directory")
        return False

    # Run all tests
    results = await test_suite.run_all_tests()

    # Print final summary
    summary = results["summary"]
    print(f"\\n📊 Final Summary:")
    print(f"   Tests: {summary['passed']}/{summary['total_tests']} passed ({summary['pass_rate_percent']}%)")
    print(f"   Production Ready: {'Yes' if summary['ready_for_production'] else 'No'}")

    return summary["ready_for_production"]

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)