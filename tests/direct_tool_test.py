#!/usr/bin/env python3
"""
Direct Tool Testing - Tests MCP tools by calling functions directly
"""

import sys
import json
import time
import traceback
from pathlib import Path

# Add server path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import the actual tool functions from the server
from server import (
    get_job_status, get_job_result, get_job_log, cancel_job, list_jobs,
    extract_dna_embeddings, extract_dna_embeddings_v2,
    submit_dna_embeddings, submit_dna_embeddings_v2
)

class DirectToolTester:
    def __init__(self):
        self.test_results = {}
        self.test_data_file = Path("examples/data/ft/6/dev.tsv")
        self.results_dir = Path("tests/results")
        self.results_dir.mkdir(exist_ok=True)

    def run_all_tests(self):
        """Run all direct tool tests"""
        print("🧪 Direct Tool Testing")
        print("=" * 40)

        if not self.test_data_file.exists():
            print(f"❌ Test data not found: {self.test_data_file}")
            return False

        # Test job management tools
        self.test_job_management()

        # Test sync tools
        self.test_sync_tools()

        # Test submit workflow
        self.test_submit_workflow()

        # Generate summary
        self.generate_summary()
        return self.test_results["summary"]["all_passed"]

    def test_job_management(self):
        """Test job management functions"""
        print("\\n📋 Testing Job Management...")

        # Test list_jobs
        self.run_test("list_jobs", list_jobs, {})

        # Test get_job_status with fake ID (should handle gracefully)
        self.run_test("get_job_status", get_job_status, {"job_id": "fake-job-id"})

    def test_sync_tools(self):
        """Test synchronous embedding tools"""
        print("\\n⚡ Testing Sync Tools...")

        # Test extract_dna_embeddings
        params_v1 = {
            "input_file": str(self.test_data_file),
            "output_file": str(self.results_dir / "test_embeddings_v1.npy"),
            "k_mer": 6,
            "pooling_strategy": "cls",
            "max_seq_length": 100
        }
        self.run_test("extract_dna_embeddings", extract_dna_embeddings, params_v1)

        # Test extract_dna_embeddings_v2
        params_v2 = {
            "input_file": str(self.test_data_file),
            "output_file": str(self.results_dir / "test_embeddings_v2.npy"),
            "k_mer": 6,
            "pooling_strategy": "mean",
            "batch_size": 16,
            "max_rows": 50  # Limit for testing
        }
        self.run_test("extract_dna_embeddings_v2", extract_dna_embeddings_v2, params_v2)

    def test_submit_workflow(self):
        """Test submit API workflow"""
        print("\\n📨 Testing Submit Workflow...")

        # Submit a job
        submit_params = {
            "input_file": str(self.test_data_file),
            "output_dir": str(self.results_dir / "submit_test"),
            "k_mer": 6,
            "pooling_strategy": "cls",
            "job_name": "test_submit_job",
            "max_rows": 20  # Small for quick test
        }

        submit_result = self.run_test("submit_dna_embeddings_v2", submit_dna_embeddings_v2, submit_params)

        if submit_result and submit_result.get("status") == "submitted":
            job_id = submit_result.get("job_id")
            print(f"    📝 Job submitted: {job_id}")

            # Test getting status
            self.run_test("get_job_status", get_job_status, {"job_id": job_id})

            # Wait a bit and check again
            print("    ⏱️  Waiting 10 seconds...")
            time.sleep(10)

            final_status = self.run_test("get_job_status", get_job_status, {"job_id": job_id})

            # Try to get result if completed
            if final_status and final_status.get("status") == "completed":
                self.run_test("get_job_result", get_job_result, {"job_id": job_id})

            # Get logs regardless of status
            self.run_test("get_job_log", get_job_log, {"job_id": job_id, "tail": 10})

    def run_test(self, test_name: str, func, params: dict):
        """Run a single test"""
        try:
            print(f"  🔍 Testing {test_name}...")
            start_time = time.time()

            result = func(**params)

            execution_time = time.time() - start_time

            # Check if result indicates success
            success = True
            error_msg = None

            if isinstance(result, dict):
                if result.get("status") == "error":
                    success = False
                    error_msg = result.get("message", "Unknown error")
                elif result.get("error"):
                    success = False
                    error_msg = result.get("error")

            self.test_results[test_name] = {
                "status": "passed" if success else "failed",
                "execution_time": round(execution_time, 3),
                "result": result,
                "params": params,
                "error": error_msg
            }

            if success:
                print(f"    ✅ {test_name}: {execution_time:.3f}s")
            else:
                print(f"    ❌ {test_name}: {error_msg}")

            return result

        except Exception as e:
            error_msg = str(e)
            self.test_results[test_name] = {
                "status": "failed",
                "error": error_msg,
                "params": params,
                "traceback": traceback.format_exc()
            }
            print(f"    ❌ {test_name}: {error_msg}")
            return None

    def generate_summary(self):
        """Generate test summary"""
        total = len(self.test_results)
        passed = sum(1 for t in self.test_results.values() if t.get("status") == "passed")
        failed = total - passed

        self.test_results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": round(passed/total*100, 1) if total > 0 else 0,
            "all_passed": failed == 0
        }

        print(f"\\n📊 Test Summary:")
        print(f"   Total: {total}")
        print(f"   Passed: {passed}")
        print(f"   Failed: {failed}")
        print(f"   Pass Rate: {self.test_results['summary']['pass_rate']}%")

        # Save results
        results_file = self.results_dir / "direct_test_results.json"
        with open(results_file, "w") as f:
            json.dump(self.test_results, f, indent=2, default=str)
        print(f"\\n📄 Detailed results: {results_file}")

if __name__ == "__main__":
    tester = DirectToolTester()
    success = tester.run_all_tests()

    if success:
        print("\\n🎉 All tests passed! MCP server is ready for production.")
    else:
        print("\\n⚠️  Some tests failed. Check the issues above.")

    sys.exit(0 if success else 1)