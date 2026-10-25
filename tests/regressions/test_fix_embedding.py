#!/usr/bin/env python3
"""Regression tests for DNABERT embedding correctness and failure handling."""

import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import dna_embedding_v2  # noqa: E402
import dna_sequence_embedding  # noqa: E402
from lib.dna_utils import prepare_sequences_for_dnabert, seq2kmer  # noqa: E402
from lib.io import save_embeddings  # noqa: E402

_use_case_spec = importlib.util.spec_from_file_location(
    "use_case_6_under_test",
    PROJECT_ROOT / "examples/use_case_6_sequence_embedding.py",
)
use_case_6 = importlib.util.module_from_spec(_use_case_spec)
_use_case_spec.loader.exec_module(use_case_6)


class FakeTokenizer:
    def encode_plus(self, sequence, **kwargs):
        max_length = kwargs["max_length"]
        input_ids = torch.ones((1, max_length), dtype=torch.long)
        attention_mask = torch.ones((1, max_length), dtype=torch.long)
        input_ids[:, 0] = 101
        input_ids[:, -1] = 102
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class FakeModel:
    def __call__(self, input_ids, attention_mask):
        batch, length = input_ids.shape
        hidden = torch.zeros((batch, length, 768), dtype=torch.float32)
        hidden[:, 0, :] = 1.0
        hidden[:, 1:, :] = 0.5
        return (hidden,)


class SequencePreparationTests(unittest.TestCase):
    def test_pretokenized_kmer_and_raw_prepare_equivalently(self):
        raw = ("ACGT" * 25) + "A"
        kmer = seq2kmer(raw, 6)
        prepared_raw = prepare_sequences_for_dnabert(
            [raw], kmer=6, max_length=100, validate=True
        )[0]
        prepared_kmer = prepare_sequences_for_dnabert(
            [kmer], kmer=6, max_length=100, validate=True
        )[0]
        self.assertEqual(prepared_raw, prepared_kmer)
        self.assertEqual(len(prepared_raw.split()), 96)

    def test_validation_rejects_invalid_nucleotide(self):
        with self.assertRaises(ValueError):
            prepare_sequences_for_dnabert(
                ["ACGTN"], kmer=6, max_length=100, validate=True
            )


class PoolingTests(unittest.TestCase):
    def test_max_pool_ignores_padding(self):
        hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]]])
        mask = torch.tensor([[1, 1, 0]])
        pooled = dna_embedding_v2.apply_pooling(hidden, "max", mask)
        self.assertTrue(torch.equal(pooled, torch.tensor([[3.0, 4.0]])))

    def test_batch_failure_propagates(self):
        class BrokenModel:
            def __call__(self, **kwargs):
                raise RuntimeError("model failed")

        config = {
            "kmer": 6,
            "max_seq_length": 100,
            "batch_size": 1,
            "pooling": "cls",
            "device": "cpu",
            "save_format": "npy",
        }
        with self.assertRaises(RuntimeError):
            dna_embedding_v2.process_sequence_batch(
                BrokenModel(), FakeTokenizer(), [seq2kmer("ACGT" * 10, 6)], config,
                torch.device("cpu")
            )


class ConfigTests(unittest.TestCase):
    def test_nested_config_is_flattened(self):
        from lib.config import flatten_embedding_config

        flat = flatten_embedding_config(
            {
                "_description": "test",
                "model": {"kmer": 4, "model_path": "/model", "device": "cpu"},
                "processing": {
                    "max_seq_length": 50,
                    "batch_size": 1,
                    "pooling": "mean",
                },
                "output": {"save_format": "csv"},
            }
        )
        self.assertEqual(
            flat,
            {
                "kmer": 4,
                "model_path": "/model",
                "device": "cpu",
                "max_seq_length": 50,
                "batch_size": 1,
                "pooling": "mean",
                "save_format": "csv",
            },
        )

    def test_unknown_config_key_is_rejected(self):
        from lib.config import flatten_embedding_config

        with self.assertRaises(ValueError):
            flatten_embedding_config({"processing": {"unknown": 1}})


class EmbeddingRunTests(unittest.TestCase):
    def write_tsv(self, path, sequences):
        pd.DataFrame({"sequence": sequences, "label": [0] * len(sequences)}).to_csv(
            path, sep="\t", index=False
        )

    def test_estimate_memory_does_not_load_model(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            input_file = root / "input.tsv"
            self.write_tsv(input_file, ["ACGT" * 20])
            with mock.patch.object(
                dna_embedding_v2,
                "load_dnabert_model",
                side_effect=AssertionError("model must not load"),
            ):
                result = dna_embedding_v2.run_dna_embedding_v2(
                    input_file=input_file,
                    estimate_memory=True,
                    device="cpu",
                )
        self.assertIn("memory_estimates", result)
        self.assertNotIn("embeddings", result)
        self.assertEqual(result["memory_estimates"]["total_attention_mb"], 0)

    def test_all_invalid_sequences_fail_before_model_load(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            input_file = root / "invalid.tsv"
            self.write_tsv(input_file, ["AG", "NNNNNN"])
            with mock.patch.object(
                dna_embedding_v2,
                "load_dnabert_model",
                side_effect=AssertionError("model must not load"),
            ):
                with self.assertRaises(ValueError):
                    dna_embedding_v2.run_dna_embedding_v2(
                        input_file=input_file,
                        validate_sequences=True,
                        device="cpu",
                    )

    def test_successful_run_does_not_write_dummy_attention(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            input_file = root / "input.tsv"
            output_dir = root / "output"
            self.write_tsv(input_file, ["ACGT" * 20, "TGCA" * 20])
            with mock.patch.object(
                dna_embedding_v2,
                "load_dnabert_model",
                return_value=(FakeModel(), FakeTokenizer()),
            ), mock.patch.object(
                dna_embedding_v2,
                "build_provenance",
                return_value={"mode": "full"},
            ):
                result = dna_embedding_v2.run_dna_embedding_v2(
                    input_file=input_file,
                    output_file=output_dir,
                    batch_size=2,
                    pooling="cls",
                    device="cpu",
                )
            self.assertFalse((output_dir / "attention_weights.npy").exists())
            params = json.loads((output_dir / "extraction_params.json").read_text())
            self.assertIsNone(params["attention_shape"])
        self.assertEqual(result["embeddings"].shape, (2, 768))

    def test_v1_rejects_invalid_pooling_before_model_load(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            input_file = root / "input.tsv"
            self.write_tsv(input_file, ["ACGT" * 20])
            with mock.patch.object(
                dna_sequence_embedding,
                "load_dnabert_model",
                side_effect=AssertionError("model must not load"),
            ):
                with self.assertRaises(ValueError):
                    dna_sequence_embedding.run_dna_embedding(
                        input_file=input_file,
                        pooling="bogus",
                        device="cpu",
                    )


class OutputSafetyTests(unittest.TestCase):
    def test_save_embeddings_rejects_nonempty_output(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            output_dir = Path(tmp) / "output"
            output_dir.mkdir()
            sentinel = output_dir / "sentinel"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                save_embeddings(
                    np.zeros((1, 768), dtype=np.float32),
                    pd.DataFrame({"sequence": ["ACGT"], "label": [0]}),
                    output_dir,
                )
            self.assertEqual(sentinel.read_text(), "keep")

    def test_use_case_6_does_not_write_dummy_attention(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            output_dir = Path(tmp) / "output"
            args = SimpleNamespace(
                max_seq_length=100,
                batch_size=1,
                pooling="cls",
                output_dir=str(output_dir),
                save_format="npy",
                kmer=6,
            )
            data = pd.DataFrame(
                {"sequence": [seq2kmer("ACGT" * 20, 6)], "label": [0]}
            )
            embeddings, attention = use_case_6.extract_embeddings(
                FakeModel(), FakeTokenizer(), data["sequence"].tolist(),
                args, torch.device("cpu")
            )
            use_case_6.save_embeddings(embeddings, attention, data, args)
            self.assertFalse((output_dir / "attention_weights.npy").exists())
            self.assertIsNone(attention)


if __name__ == "__main__":
    unittest.main(verbosity=2)
