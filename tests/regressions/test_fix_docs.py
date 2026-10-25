#!/usr/bin/env python3
"""Regression tests for documentation and test-entrypoint drift."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)


class DocumentationTests(unittest.TestCase):
    def read_project_file(self, relative_path):
        return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")

    def test_fastmcp_install_uses_current_client_subcommands(self):
        readme = self.read_project_file("README.md")
        self.assertIn(
            "fastmcp install claude-code src/server.py --name DNABERT",
            readme,
        )
        self.assertIn(
            "fastmcp install gemini-cli src/server.py --name DNABERT",
            readme,
        )
        self.assertNotIn("fastmcp install src/server.py", readme)

    def test_documentation_has_no_workstation_specific_paths(self):
        for relative_path in ("README.md", "scripts/README.md", "examples/README.md"):
            self.assertNotIn(
                "/home/xux/",
                self.read_project_file(relative_path),
                relative_path,
            )

    def test_documented_test_entries_exist(self):
        readme = self.read_project_file("README.md")
        scripts_readme = self.read_project_file("scripts/README.md")
        for relative_path in (
            "tests/validate_mcp_functionality.py",
            "tests/test_server_functions.py",
            "tests/test_sync_tool.py",
            "tests/test_dnabert_env.py",
        ):
            self.assertTrue(
                (PROJECT_ROOT / relative_path).is_file(),
                relative_path,
            )
        self.assertIn("python tests/test_server_functions.py", readme)
        self.assertIn("python tests/test_sync_tool.py", readme)
        self.assertIn("python tests/test_dnabert_env.py", scripts_readme)

    def test_script_debug_guidance_matches_argparse(self):
        scripts_readme = self.read_project_file("scripts/README.md")
        self.assertNotIn("--debug", scripts_readme)
        parser_sources = "\n".join(
            self.read_project_file(path)
            for path in (
                "scripts/dna_sequence_embedding.py",
                "scripts/dna_embedding_v2.py",
            )
        )
        self.assertNotIn("--debug", parser_sources)

    def test_example_dataset_counts_and_columns_match_files(self):
        examples_readme = self.read_project_file("examples/README.md")
        datasets = {}
        for name in ("train.tsv", "dev.tsv"):
            with (PROJECT_ROOT / "examples/data/ft/6" / name).open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.reader(handle, delimiter="\t"))
            datasets[name] = {
                "columns": rows[0],
                "count": len(rows) - 1,
            }

        self.assertEqual(datasets["train.tsv"]["columns"], ["sequence", "label"])
        self.assertEqual(datasets["dev.tsv"]["columns"], ["sequence", "label"])
        self.assertEqual(datasets["train.tsv"]["count"], 32366)
        self.assertEqual(datasets["dev.tsv"]["count"], 1000)
        self.assertIn("32,366 sequences", examples_readme)
        self.assertIn("1,000 sequences", examples_readme)
        self.assertIn("sequence\\tlabel", examples_readme)
        self.assertNotIn("label\\tsequence", examples_readme)
        self.assertNotIn("~500k sequences", examples_readme)
        self.assertNotIn("~15k sequences", examples_readme)


class LegacyTestEntrypointTests(unittest.TestCase):
    def run_script(self, relative_path):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            env = os.environ.copy()
            env.update(
                {
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "DNABERT_MCP_JOBS_DIR": str(Path(tmp) / "jobs"),
                    "DNABERT_MCP_OUTPUT_ROOTS": tmp,
                }
            )
            return subprocess.run(
                [sys.executable, str(PROJECT_ROOT / relative_path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )

    def test_server_function_test_passes_all_checks_from_any_cwd(self):
        completed = self.run_script("tests/test_server_functions.py")
        output = completed.stdout + completed.stderr
        self.assertEqual(completed.returncode, 0, output)
        self.assertIn("Passed: 4/4", output)

    def test_tool_listing_works_from_any_cwd(self):
        completed = self.run_script("tests/test_tools.py")
        output = completed.stdout + completed.stderr
        self.assertEqual(completed.returncode, 0, output)
        self.assertIn("Found 20 tools", output)

    def test_basic_mcp_test_uses_supported_apis(self):
        completed = self.run_script("tests/test_mcp_basic.py")
        output = completed.stdout + completed.stderr
        self.assertEqual(completed.returncode, 0, output)
        self.assertIn("Passed: 3/3", output)
        source = (PROJECT_ROOT / "tests/test_mcp_basic.py").read_text(encoding="utf-8")
        self.assertNotIn("--list-tools", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
