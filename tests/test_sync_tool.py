#!/usr/bin/env python3
"""Fast, model-free smoke tests for the synchronous MCP bridge."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def test_extract_dna_embeddings():
    """Exercise the bridge protocol without loading the real model."""
    print("Testing extract_dna_embeddings bridge...")
    try:
        import server

        with tempfile.TemporaryDirectory(prefix="dnabert-mcp-sync-test-") as temp_dir:
            temp_path = Path(temp_dir)
            input_file = temp_path / "input.tsv"
            input_file.write_text("sequence\tlabel\nAAAAAA\t0\n")
            interpreter = temp_path / "fake_python"
            interpreter.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "request = json.load(sys.stdin)\n"
                "print(json.dumps({'status': 'success', "
                "'embeddings_shape': [1, 768], 'num_sequences': 1, "
                "'output_files': {}, 'config': request['arguments']}))\n"
            )
            interpreter.chmod(0o755)
            env = {
                "DNABERT_MCP_PY36": str(interpreter),
                "DNABERT_MCP_OUTPUT_ROOTS": str(temp_path),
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
        print(json.dumps(result, indent=2))
        return result.get("status") == "success"
    except Exception as exc:
        print(f"Error testing sync bridge: {exc}")
        return False


def test_job_submission():
    """Verify submit_dna_embeddings forwards a valid job request."""
    print("\nTesting async job submission...")
    try:
        import server

        with mock.patch.object(
            server.job_manager,
            "submit_job",
            return_value={"status": "submitted", "job_id": "deadbeef"},
        ) as submit:
            tools = asyncio.run(server.mcp.get_tools())
            result = asyncio.run(
                tools["submit_dna_embeddings"].run(
                    {
                        "input_file": "examples/data/ft/6/dev.tsv",
                        "batch_size": 2,
                        "job_name": "test_job",
                    }
                )
            )
        result = result.structured_content
        kwargs = submit.call_args.kwargs
        return (
            result.get("status") == "submitted"
            and result.get("job_id") == "deadbeef"
            and kwargs["args"]["input"] == "examples/data/ft/6/dev.tsv"
        )
    except Exception as exc:
        print(f"Error testing job submission: {exc}")
        return False


def main():
    print("=== Sync Tool Test ===\n")
    results = [test_extract_dna_embeddings(), test_job_submission()]
    print(f"\n=== Test Results ===\nPassed: {sum(results)}/{len(results)}")
    if all(results):
        print("All sync tool tests passed.")
        return 0
    print("Sync tool tests failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
