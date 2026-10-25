#!/usr/bin/env python3
"""Regression tests for placeholder-tool semantics and documentation."""

import asyncio
import os
import sys
import unittest
from pathlib import Path

from fastmcp import Client
from fastmcp.exceptions import ToolError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/placeholder-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DNABERT_MCP_JOBS_DIR", str(TEST_TMP / "jobs"))

sys.path.insert(0, str(PROJECT_ROOT / "src"))
import server  # noqa: E402


PLACEHOLDER_CALLS = {
    "generate_dna_sequences": {
        "prompts": ["ATCG"],
    },
    "predict_variant_effects": {
        "variants_file": "/data1024/macromnex/tmp/placeholder-tests/variants.csv",
    },
    "score_sequences": {
        "sequences_file": "/data1024/macromnex/tmp/placeholder-tests/sequences.fa",
    },
    "submit_dna_generation": {
        "prompts": ["ATCG"],
    },
    "submit_variant_effect_prediction": {
        "variants_file": "/data1024/macromnex/tmp/placeholder-tests/variants.csv",
    },
    "submit_sequence_embeddings": {
        "sequences_file": "/data1024/macromnex/tmp/placeholder-tests/sequences.fa",
    },
    "submit_sequence_scoring": {
        "sequences_file": "/data1024/macromnex/tmp/placeholder-tests/sequences.fa",
    },
    "submit_phage_genome_design": {
        "reference_file": "/data1024/macromnex/tmp/placeholder-tests/reference.fa",
    },
    "submit_batch_dna_generation": {
        "prompt_files": [
            "/data1024/macromnex/tmp/placeholder-tests/prompts.txt",
        ],
    },
    "submit_batch_sequence_analysis": {
        "sequence_files": [
            "/data1024/macromnex/tmp/placeholder-tests/sequences.fa",
        ],
    },
}


class PlaceholderToolTests(unittest.TestCase):
    def test_every_placeholder_returns_a_protocol_error(self):
        async def invoke_all():
            tools = await server.mcp.get_tools()
            failures = []
            for name, arguments in PLACEHOLDER_CALLS.items():
                try:
                    result = await tools[name].run(arguments)
                except ToolError as exc:
                    message = str(exc)
                    if "NOT_IMPLEMENTED" not in message:
                        failures.append(f"{name}: wrong error {message!r}")
                except Exception as exc:
                    failures.append(f"{name}: unexpected {type(exc).__name__}: {exc}")
                else:
                    failures.append(f"{name}: returned non-error {result!r}")
            return failures

        self.assertEqual(asyncio.run(invoke_all()), [])

    def test_placeholder_descriptions_are_marked_unimplemented(self):
        async def descriptions():
            tools = await server.mcp.get_tools()
            return {
                name: tools[name].description
                for name in PLACEHOLDER_CALLS
            }

        missing = sorted(
            name
            for name, description in asyncio.run(descriptions()).items()
            if "[NOT IMPLEMENTED]" not in description
        )
        self.assertEqual(missing, [])

    def test_placeholder_calls_do_not_create_jobs(self):
        jobs_dir = Path(os.environ["DNABERT_MCP_JOBS_DIR"])
        before = set(jobs_dir.iterdir()) if jobs_dir.exists() else set()
        self.test_every_placeholder_returns_a_protocol_error()
        after = set(jobs_dir.iterdir()) if jobs_dir.exists() else set()
        self.assertEqual(after, before)

    def test_every_placeholder_sets_protocol_is_error(self):
        async def invoke_all():
            failures = []
            async with Client(server.mcp) as client:
                for name, arguments in PLACEHOLDER_CALLS.items():
                    result = await client.call_tool(
                        name,
                        arguments,
                        raise_on_error=False,
                    )
                    if not result.is_error:
                        failures.append(name)
                    text = result.content[0].text
                    if "NOT_IMPLEMENTED" not in text:
                        failures.append(f"{name}: {text}")
            return failures

        self.assertEqual(asyncio.run(invoke_all()), [])

    def test_readme_documents_every_registered_tool(self):
        async def tool_names():
            return set((await server.mcp.get_tools()).keys())

        registered = asyncio.run(tool_names())
        for relative in ("README.md", "reports/step6_mcp_tools.md"):
            with self.subTest(document=relative):
                text = (PROJECT_ROOT / relative).read_text()
                missing = sorted(
                    name for name in registered if f"`{name}`" not in text
                )
                self.assertEqual(missing, [])

        report = " ".join(
            (PROJECT_ROOT / "reports/step6_mcp_tools.md").read_text().split()
        )
        self.assertIn("calls raise an MCP protocol error", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
