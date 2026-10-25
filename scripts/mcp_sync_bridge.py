#!/usr/bin/env python3
"""Run a sync embedding request inside the legacy DNABERT environment."""

import contextlib
import io
import json
import sys
import time
import traceback


def _serialize_result(result, elapsed):
    metadata = result.get("metadata")
    embeddings = result.get("embeddings")
    response = {
        "status": "success",
        "config": result.get("config", {}),
        "output_files": result.get("output_files", {}),
        "num_sequences": len(metadata) if metadata is not None else None,
        "processing_time": round(elapsed, 3),
        "provenance": result.get("provenance"),
    }
    if embeddings is not None:
        response["embeddings_shape"] = list(embeddings.shape)
    if "memory_estimates" in result:
        response["memory_estimates"] = result["memory_estimates"]
        response["is_estimate_only"] = True
    return response


def main():
    captured = io.StringIO()
    try:
        request = json.load(sys.stdin)
        tool = request["tool"]
        arguments = request["arguments"]

        with contextlib.redirect_stdout(captured):
            if tool == "dna_sequence_embedding":
                from dna_sequence_embedding import run_dna_embedding

                started = time.time()
                result = run_dna_embedding(**arguments)
            elif tool == "dna_embedding_v2":
                from dna_embedding_v2 import run_dna_embedding_v2

                started = time.time()
                result = run_dna_embedding_v2(**arguments)
            else:
                raise ValueError(f"Unsupported sync tool: {tool}")
            elapsed = time.time() - started

        response = _serialize_result(result, elapsed)
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        log_text = captured.getvalue().strip()
        if log_text:
            sys.stderr.write(log_text + "\n")
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        traceback.print_exc(file=sys.stderr)
        sys.stdout.write(
            json.dumps({"status": "error", "error": str(exc)}) + "\n"
        )
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
