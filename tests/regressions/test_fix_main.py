#!/usr/bin/env python3
"""Regression tests for the round-1 ABI, job, and path fixes."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DNABERT_MCP_JOBS_DIR", str(TEST_TMP / "global-jobs"))

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

import server  # noqa: E402
from common import validate_job_id, validate_output_directory  # noqa: E402
from jobs.manager import JobManager  # noqa: E402


def wait_for_terminal(manager, job_id, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = manager.get_job_status(job_id)
        if status.get("status") in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not terminate")


class SyncBridgeTests(unittest.TestCase):
    def test_sync_tool_uses_configured_python_process(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            tmp_path = Path(tmp)
            input_file = tmp_path / "input.tsv"
            input_file.write_text("sequence\tlabel\nAAAAAA\t0\n")
            interpreter = tmp_path / "fake_python"
            interpreter.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "request = json.load(sys.stdin)\n"
                "print(json.dumps({'status': 'success', "
                "'embeddings_shape': [1, 768], 'num_sequences': 1, "
                "'output_files': {}, 'config': request['arguments'], "
                "'processing_time': 0.01}))\n"
            )
            interpreter.chmod(0o755)
            env = {
                "DNABERT_MCP_PY36": str(interpreter),
                "DNABERT_MCP_OUTPUT_ROOTS": str(tmp_path),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                result = server._run_sync_embedding(
                    "dna_sequence_embedding",
                    {
                        "input_file": str(input_file),
                        "output_file": None,
                        "batch_size": 1,
                        "pooling": "cls",
                        "kmer": 6,
                        "max_seq_length": 100,
                        "device": "cpu",
                    },
                )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["embeddings_shape"], [1, 768])

    def test_sync_bridge_failure_is_a_protocol_error(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            tmp_path = Path(tmp)
            input_file = tmp_path / "input.tsv"
            input_file.write_text("sequence\tlabel\nAAAAAA\t0\n")
            interpreter = tmp_path / "fake_python"
            interpreter.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "sys.stderr.write('bridge exploded\\n')\n"
                "raise SystemExit(7)\n"
            )
            interpreter.chmod(0o755)
            env = {
                "DNABERT_MCP_PY36": str(interpreter),
                "DNABERT_MCP_OUTPUT_ROOTS": str(tmp_path),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                with self.assertRaises(server.ToolError):
                    server._run_sync_embedding(
                        "dna_sequence_embedding",
                        {
                            "input_file": str(input_file),
                            "output_file": None,
                            "batch_size": 1,
                            "pooling": "cls",
                            "kmer": 6,
                            "max_seq_length": 100,
                            "device": "cpu",
                        },
                    )


class SchemaTests(unittest.TestCase):
    def test_scientific_arguments_publish_enum_constraints(self):
        tools = asyncio.run(server.mcp.get_tools())
        schema = tools["extract_dna_embeddings_v2"].parameters
        self.assertEqual(schema["properties"]["pooling"]["enum"], ["cls", "mean", "max"])
        self.assertEqual(schema["properties"]["kmer"]["enum"], [3, 4, 5, 6])
        self.assertEqual(
            set(schema["properties"]["device"]["enum"]), {"auto", "cpu", "cuda"}
        )


class AsyncToolWiringTests(unittest.TestCase):
    def call_tool(self, name, arguments):
        async def invoke():
            tools = await server.mcp.get_tools()
            return await tools[name].run(arguments)

        return asyncio.run(invoke())

    def test_v2_submit_forwards_boolean_and_output_dir(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            output_dir = Path(tmp) / "output"
            with mock.patch.object(
                server.job_manager,
                "submit_job",
                return_value={"status": "submitted", "job_id": "deadbeef"},
            ) as submit:
                self.call_tool(
                    "submit_dna_embeddings_v2",
                    {
                        "input_file": str(Path(tmp) / "input.tsv"),
                        "validate_sequences": True,
                        "output_dir": str(output_dir),
                    },
                )
            kwargs = submit.call_args.kwargs
        self.assertTrue(kwargs["args"]["validate_sequences"])
        self.assertEqual(kwargs["output_dir"], str(output_dir))
        self.assertTrue(kwargs["script_path"].endswith("dna_embedding_v2.py"))

    def test_batch_submit_uses_dedicated_worker_and_list_args(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            output_dir = Path(tmp) / "output"
            inputs = [str(Path(tmp) / "a.tsv"), str(Path(tmp) / "b.tsv")]
            with mock.patch.object(
                server.job_manager,
                "submit_job",
                return_value={"status": "submitted", "job_id": "deadbeef"},
            ) as submit:
                self.call_tool(
                    "submit_batch_dna_embeddings",
                    {"input_files": inputs, "output_dir": str(output_dir)},
                )
            kwargs = submit.call_args.kwargs
        self.assertEqual(kwargs["args"]["input_files"], inputs)
        self.assertNotIn("batch_mode", kwargs["args"])
        self.assertEqual(kwargs["output_dir"], str(output_dir))
        self.assertTrue(kwargs["script_path"].endswith("batch_dna_embedding.py"))


class PathSafetyTests(unittest.TestCase):
    def test_job_id_rejects_paths(self):
        with self.assertRaises(ValueError):
            validate_job_id("/data1024/macromnex/tmp/not-a-job")
        with self.assertRaises(ValueError):
            validate_job_id("../escape")
        self.assertEqual(validate_job_id("deadbeef"), "deadbeef")

    def test_output_directory_must_stay_under_configured_root(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp) / "allowed"
            root.mkdir()
            outside = Path(tmp) / "outside"
            outside.mkdir()
            with self.assertRaises(ValueError):
                validate_output_directory(outside, [root])
            self.assertEqual(
                validate_output_directory(root / "new-output", [root]),
                (root / "new-output").resolve(),
            )

    def test_existing_nonempty_output_directory_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp) / "allowed"
            output = root / "output"
            output.mkdir(parents=True)
            (output / "sentinel").write_text("keep")
            with self.assertRaises(ValueError):
                validate_output_directory(output, [root])

    def test_existing_empty_output_directory_is_rejected_for_new_jobs(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp) / "allowed"
            output = root / "output"
            output.mkdir(parents=True)
            with self.assertRaises(ValueError):
                validate_output_directory(output, [root])


class JobManagerTests(unittest.TestCase):
    def make_manager(self, root):
        return JobManager(
            jobs_dir=root / "jobs",
            python_executable=sys.executable,
            output_roots=[root],
            reconcile=True,
        )

    def test_build_command_encodes_bools_and_lists(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            manager = self.make_manager(root)
            command = manager._build_command(
                str(root / "worker.py"),
                {
                    "validate_sequences": True,
                    "batch_mode": False,
                    "input_files": ["a.tsv", "b.tsv"],
                },
                root / "output",
            )
        self.assertEqual(command[0], str(Path(sys.executable).resolve()))
        self.assertIn("--validate-sequences", command)
        self.assertNotIn("True", command)
        self.assertIn("--no-batch-mode", command)
        value_index = command.index("--input-files") + 1
        self.assertEqual(json.loads(command[value_index]), ["a.tsv", "b.tsv"])

    def test_output_dir_is_honored(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            worker = root / "worker.py"
            worker.write_text(
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'marker.txt').write_text('ok')\n"
            )
            requested = root / "requested"
            manager = self.make_manager(root)
            submitted = manager.submit_job(str(worker), {}, output_dir=str(requested))
            self.assertEqual(submitted["status"], "submitted")
            final = wait_for_terminal(manager, submitted["job_id"])
            self.assertEqual(final["status"], "completed")
            self.assertTrue((requested / "marker.txt").is_file())
            self.assertFalse((manager.jobs_dir / submitted["job_id"] / "output").exists())

    def test_nonempty_output_dir_is_rejected_without_starting_job(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            requested = root / "requested"
            requested.mkdir()
            (requested / "sentinel").write_text("keep")
            worker = root / "worker.py"
            worker.write_text("raise SystemExit(99)\n")
            manager = self.make_manager(root)
            result = manager.submit_job(str(worker), {}, output_dir=str(requested))
            self.assertEqual(result["status"], "error")
            self.assertIn("output", result["error"].lower())
            self.assertEqual((requested / "sentinel").read_text(), "keep")

    def test_result_files_use_relative_paths_to_avoid_batch_collisions(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            worker = root / "worker.py"
            worker.write_text(
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
                "for name in ('dev_a', 'dev_b'):\n"
                "    child = out / name\n"
                "    child.mkdir(parents=True, exist_ok=True)\n"
                "    (child / 'embeddings.npy').write_bytes(b'x')\n"
            )
            manager = self.make_manager(root)
            submitted = manager.submit_job(
                str(worker), {}, output_dir=str(root / "requested")
            )
            self.assertEqual(submitted["status"], "submitted")
            wait_for_terminal(manager, submitted["job_id"])
            result = manager.get_job_result(submitted["job_id"])
        self.assertEqual(result["status"], "success")
        self.assertEqual(
            set(result["result"]["files"]),
            {"dev_a/embeddings.npy", "dev_b/embeddings.npy"},
        )

    def test_get_job_status_rejects_absolute_job_path(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            canary = root / "canary"
            canary.mkdir()
            (canary / "metadata.json").write_text(
                json.dumps(
                    {
                        "job_id": "canary",
                        "job_name": "canary",
                        "status": "completed",
                    }
                )
            )
            manager = self.make_manager(root)
            result = manager.get_job_status(str(canary))
        self.assertEqual(result["status"], "error")
        self.assertIn("invalid", result["error"].lower())

    def test_restart_reconciles_stale_running_job(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            job_dir = root / "jobs" / "deadbeef"
            job_dir.mkdir(parents=True)
            stale_script = root / "stale_worker.py"
            stale_script.write_text("import time\ntime.sleep(60)\n")
            child = subprocess.Popen(
                [sys.executable, str(stale_script)],
                start_new_session=True,
            )
            try:
                (job_dir / "metadata.json").write_text(
                    json.dumps(
                        {
                            "job_id": "deadbeef",
                            "job_name": "stale",
                            "script": str(stale_script),
                            "args": {},
                            "status": "running",
                            "pid": child.pid,
                            "pgid": os.getpgid(child.pid),
                            "submitted_at": "2026-01-01T00:00:00",
                            "started_at": "2026-01-01T00:00:01",
                            "completed_at": None,
                            "error": None,
                        }
                    )
                )
                manager = self.make_manager(root)
                deadline = time.monotonic() + 5
                while child.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertIsNotNone(child.poll(), "stale process group was not terminated")
                status = manager.get_job_status("deadbeef")
                self.assertEqual(status["status"], "failed")
                self.assertIn("restart", status.get("error", "").lower())
            finally:
                if child.poll() is None:
                    os.killpg(os.getpgid(child.pid), signal.SIGKILL)
                    child.wait(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
