#!/usr/bin/env python3
"""Regression tests for run provenance and non-persisting default output."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/provenance-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
TOKENIZER_FILES = (
    "config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.txt",
)

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import dna_embedding_v2  # noqa: E402
import dna_sequence_embedding  # noqa: E402
import mcp_sync_bridge  # noqa: E402


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokenizer_sha256(path):
    digest = hashlib.sha256()
    for name in TOKENIZER_FILES:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((Path(path) / name).read_bytes())
    return digest.hexdigest()


class ProvenanceFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.input_file = self.root / "input.tsv"
        self.input_file.write_text("sequence\tlabel\nAAAAAA\t0\n")

        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.weights = self.model_dir / "pytorch_model.bin"
        self.weights.write_bytes(b"stub-model-weights")

        self.tokenizer_dir = self.root / "tokenizer"
        self.tokenizer_dir.mkdir()
        for index, name in enumerate(TOKENIZER_FILES):
            (self.tokenizer_dir / name).write_text(f"fixture-{index}\n")

    @property
    def config(self):
        return {
            "model_path": str(self.model_dir),
            "model_revision": "fixture-revision",
            "kmer": 6,
            "max_seq_length": 100,
            "batch_size": 1,
            "pooling": "cls",
            "device": "cpu",
            "save_format": "npy",
        }


def run_with_stubs(module, fixture, output_file=None, config=None):
    extraction_name = (
        "extract_embeddings_batch"
        if module is dna_sequence_embedding
        else "extract_embeddings_optimized"
    )
    run_name = (
        "run_dna_embedding"
        if module is dna_sequence_embedding
        else "run_dna_embedding_v2"
    )
    with mock.patch.object(
        module, "load_dnabert_model", return_value=(object(), object())
    ), mock.patch.object(
        module,
        "resolve_tokenizer_path",
        return_value=fixture.tokenizer_dir,
        create=True,
    ), mock.patch.object(
        module,
        extraction_name,
        return_value=(np.ones((1, 3), dtype=np.float32), None),
    ):
        if module is dna_sequence_embedding:
            with mock.patch.dict(
                module.DEFAULT_PATHS,
                {"model": fixture.model_dir, "tokenizer_config": fixture.root},
            ):
                return getattr(module, run_name)(
                    input_file=fixture.input_file,
                    output_file=output_file,
                    config=config or fixture.config,
                )
        return getattr(module, run_name)(
            input_file=fixture.input_file,
            output_file=output_file,
            config=config or fixture.config,
        )


class ProvenanceTests(unittest.TestCase):
    def test_documentation_matches_non_persisting_default_and_provenance(self):
        readme = " ".join((PROJECT_ROOT / "README.md").read_text().split())
        scripts_readme = " ".join(
            (PROJECT_ROOT / "scripts/README.md").read_text().split()
        )
        tool_report = " ".join(
            (PROJECT_ROOT / "reports/step6_mcp_tools.md").read_text().split()
        )
        self.assertIn("no output files are written", readme)
        self.assertIn("model/tokenizer checksums", readme)
        self.assertIn("execution provenance", scripts_readme)
        self.assertIn("User-specified; omission performs no writes", tool_report)

    def test_v1_and_v2_include_provenance_without_writing_default_output(self):
        for module in (dna_sequence_embedding, dna_embedding_v2):
            with self.subTest(module=module.__name__):
                with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
                    fixture = ProvenanceFixture(tmp)
                    result = run_with_stubs(module, fixture)

                    self.assertEqual(result["output_files"], {})
                    provenance = result["provenance"]
                    self.assertEqual(provenance["schema_version"], 1)
                    self.assertEqual(provenance["mode"], "full")
                    self.assertEqual(
                        provenance["input"]["sha256"],
                        sha256_file(fixture.input_file),
                    )
                    self.assertEqual(
                        provenance["model"]["sha256"],
                        sha256_file(fixture.weights),
                    )
                    self.assertEqual(
                        provenance["model"]["revision"],
                        "fixture-revision",
                    )
                    self.assertEqual(
                        provenance["tokenizer"]["sha256"],
                        tokenizer_sha256(fixture.tokenizer_dir),
                    )
                    self.assertEqual(provenance["device"], "cpu")
                    self.assertGreaterEqual(
                        provenance["processing_time_seconds"],
                        0.0,
                    )

                    children = {path.name for path in fixture.root.iterdir()}
                    self.assertEqual(
                        children,
                        {"input.tsv", "model", "tokenizer"},
                    )

    def test_extraction_params_persist_identical_provenance(self):
        for module in (dna_sequence_embedding, dna_embedding_v2):
            with self.subTest(module=module.__name__):
                with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
                    fixture = ProvenanceFixture(tmp)
                    output_dir = fixture.root / "output"
                    result = run_with_stubs(
                        module,
                        fixture,
                        output_file=output_dir,
                    )
                    params = json.loads(
                        (output_dir / "extraction_params.json").read_text()
                    )
                    self.assertEqual(params["provenance"], result["provenance"])

    def test_estimate_only_has_provenance_without_loading_model(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            fixture = ProvenanceFixture(tmp)
            config = dict(fixture.config, estimate_memory=True)
            with mock.patch.object(
                dna_embedding_v2,
                "load_dnabert_model",
                side_effect=AssertionError("model must not load"),
            ), mock.patch.object(
                dna_embedding_v2,
                "resolve_tokenizer_path",
                return_value=fixture.tokenizer_dir,
                create=True,
            ):
                result = dna_embedding_v2.run_dna_embedding_v2(
                    input_file=fixture.input_file,
                    config=config,
                )

            provenance = result["provenance"]
            self.assertEqual(provenance["mode"], "estimate_only")
            self.assertEqual(
                provenance["input"]["sha256"],
                sha256_file(fixture.input_file),
            )
            self.assertEqual(provenance["device"], "cpu")
            self.assertIsNone(provenance["model"]["sha256"])
            self.assertIsNone(provenance["model"]["revision"])
            self.assertIsNone(provenance["tokenizer"]["sha256"])
            self.assertEqual(result["output_files"], {})

    def test_unpinned_custom_model_does_not_fabricate_revision(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            fixture = ProvenanceFixture(tmp)
            config = dict(fixture.config)
            config.pop("model_revision")
            result = run_with_stubs(
                dna_embedding_v2,
                fixture,
                config=config,
            )
            model = result["provenance"]["model"]
            self.assertFalse(model["pinned"])
            self.assertIsNone(model["revision"])
            self.assertIsNone(model["source"])

    def test_mcp_bridge_preserves_provenance_and_numeric_timing(self):
        provenance = {
            "schema_version": 1,
            "mode": "full",
            "device": "cpu",
            "processing_time_seconds": 0.25,
        }
        response = mcp_sync_bridge._serialize_result(
            {
                "metadata": [object()],
                "embeddings": np.ones((1, 3)),
                "config": {"device": "cpu"},
                "output_files": {},
                "provenance": provenance,
            },
            elapsed=1.234,
        )
        self.assertEqual(response["provenance"], provenance)
        self.assertEqual(response["processing_time"], 1.234)
        self.assertIsInstance(response["processing_time"], float)


if __name__ == "__main__":
    unittest.main(verbosity=2)
