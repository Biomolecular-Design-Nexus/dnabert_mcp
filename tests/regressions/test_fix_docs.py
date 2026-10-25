#!/usr/bin/env python3
"""Regression tests for documentation and test-entry drift."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/doc-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
DOCS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "scripts/README.md",
    PROJECT_ROOT / "examples/README.md",
]


class DocumentationContractTests(unittest.TestCase):
    def test_user_docs_do_not_embed_host_specific_home_paths(self):
        offenders = []
        pattern = re.compile(r"/(?:home|Users)/[^/\s]+/")
        for path in DOCS:
            for line_number, line in enumerate(path.read_text().splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{line_number}")
        self.assertEqual(offenders, [])

    def test_fastmcp_install_examples_use_current_cli_grammar(self):
        install_lines = []
        for path in DOCS:
            for line in path.read_text().splitlines():
                stripped = line.strip()
                if stripped.startswith("fastmcp install "):
                    install_lines.append(stripped)
        self.assertTrue(install_lines)
        self.assertTrue(
            all(
                re.match(r"^fastmcp install (?:claude-code|gemini-cli)\b", line)
                for line in install_lines
            ),
            install_lines,
        )

    def test_documented_test_entrypoints_exist(self):
        referenced = set()
        command_pattern = re.compile(
            r"\bpython(?:3)?\s+((?:tests/)?test_[A-Za-z0-9_]+\.py)\b"
        )
        for path in DOCS:
            referenced.update(
                match.group(1) for match in command_pattern.finditer(path.read_text())
            )
        self.assertTrue(referenced)
        missing = sorted(
            relative for relative in referenced if not (PROJECT_ROOT / relative).is_file()
        )
        self.assertEqual(missing, [])

    def test_example_documentation_matches_checked_in_data(self):
        train_lines = (PROJECT_ROOT / "examples/data/ft/6/train.tsv").read_text().splitlines()
        dev_lines = (PROJECT_ROOT / "examples/data/ft/6/dev.tsv").read_text().splitlines()
        self.assertEqual(len(train_lines) - 1, 32366)
        self.assertEqual(len(dev_lines) - 1, 1000)
        self.assertEqual(train_lines[0], "sequence\tlabel")

        examples_readme = (PROJECT_ROOT / "examples/README.md").read_text()
        self.assertIn("32,366 sequences", examples_readme)
        self.assertIn("1,000 sequences", examples_readme)
        self.assertIn("sequence\\tlabel", examples_readme)
        self.assertNotIn("~500k", examples_readme)
        self.assertNotIn("~15k", examples_readme)
        self.assertNotIn("label\\tsequence", examples_readme)


class ExecutableEntrypointTests(unittest.TestCase):
    def run_project_script(self, relative, timeout=60):
        env = os.environ.copy()
        env["DNABERT_MCP_JOBS_DIR"] = str(TEST_TMP / "jobs")
        env["DNABERT_MCP_OUTPUT_ROOTS"] = str(TEST_TMP)
        return subprocess.run(
            [sys.executable, str(PROJECT_ROOT / relative)],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def test_documented_main_environment_scripts_pass_from_project_root(self):
        for relative in (
            "tests/test_server_functions.py",
            "tests/test_sync_tool.py",
            "tests/test_tools.py",
            "tests/test_mcp_basic.py",
        ):
            with self.subTest(script=relative):
                result = self.run_project_script(relative)
                self.assertEqual(
                    result.returncode,
                    0,
                    f"{relative} failed\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
                )

    def test_fastmcp_install_subcommands_are_accepted(self):
        fastmcp = Path(sys.executable).with_name("fastmcp")
        self.assertTrue(fastmcp.is_file())
        for client in ("claude-code", "gemini-cli"):
            result = subprocess.run(
                [str(fastmcp), "install", client, "--help"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_documented_debug_flag_is_supported_by_both_scripts(self):
        python36 = Path(
            os.environ.get(
                "DNABERT_MCP_PY36",
                str(PROJECT_ROOT / "env_py36/bin/python"),
            )
        )
        self.assertTrue(python36.is_file(), python36)
        for relative in (
            "scripts/dna_sequence_embedding.py",
            "scripts/dna_embedding_v2.py",
        ):
            with self.subTest(script=relative):
                result = subprocess.run(
                    [
                        str(python36),
                        str(PROJECT_ROOT / relative),
                        "--input",
                        str(TEST_TMP / "does-not-exist.tsv"),
                        "--debug",
                    ],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("Traceback", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
