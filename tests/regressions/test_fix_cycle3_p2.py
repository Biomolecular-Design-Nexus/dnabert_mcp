#!/usr/bin/env python3
"""Regression tests for BUG-DNABERT-027 and BUG-DNABERT-028."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = PROJECT_ROOT / "examples"
REPO = Path(
    os.environ.get("DNABERT_TEST_REPO", str(PROJECT_ROOT / "repo" / "DNABERT"))
)
PY36 = Path(
    os.environ.get("DNABERT_MCP_PY36", str(PROJECT_ROOT / "env_py36/bin/python"))
)
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/cycle3-fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXAMPLES_DIR))


def make_finetune_fixture(root):
    model_dir = Path(root) / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n"
    )
    (model_dir / "pytorch_model.bin").write_bytes(b"stub")
    data_dir = Path(root) / "data"
    data_dir.mkdir()
    frame = pd.DataFrame(
        {"sequence": ["AAAAAA", "AAAAAT"], "label": [0, 1]}
    )
    frame.to_csv(data_dir / "train.tsv", sep="\t", index=False)
    frame.to_csv(data_dir / "dev.tsv", sep="\t", index=False)
    return model_dir, data_dir


class FractionalEpochTests(unittest.TestCase):
    def test_wrapper_rejects_invalid_epoch_counts_before_training(self):
        import use_case_1_finetune_promoter as uc1

        for epochs in ("0", "0.01", "0.5", "1.5", "nan", "inf"):
            with self.subTest(epochs=epochs):
                with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
                    model_dir, data_dir = make_finetune_fixture(tmp)
                    output_dir = Path(tmp) / "output"
                    argv = [
                        "use_case_1_finetune_promoter.py",
                        "--model_path", str(model_dir),
                        "--data_dir", str(data_dir),
                        "--output_dir", str(output_dir),
                        "--num_train_epochs", epochs,
                        "--n_process", "1",
                    ]
                    with mock.patch.object(sys, "argv", argv), mock.patch(
                        "subprocess.run"
                    ) as run_mock:
                        with self.assertRaises(SystemExit) as raised:
                            uc1.main()

                    self.assertEqual(raised.exception.code, 1)
                    self.assertFalse(run_mock.called)
                    self.assertFalse(output_dir.exists())

    def test_wrapper_accepts_supported_integer_valued_epochs(self):
        import use_case_1_finetune_promoter as uc1

        for epochs in ("1", "1.0", "5", "5.0"):
            with self.subTest(epochs=epochs):
                with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
                    model_dir, data_dir = make_finetune_fixture(tmp)
                    output_dir = Path(tmp) / "output"
                    argv = [
                        "use_case_1_finetune_promoter.py",
                        "--model_path", str(model_dir),
                        "--data_dir", str(data_dir),
                        "--output_dir", str(output_dir),
                        "--num_train_epochs", epochs,
                        "--n_process", "1",
                    ]
                    completed = subprocess.CompletedProcess([], 0, "", "")
                    with mock.patch.object(sys, "argv", argv), mock.patch(
                        "subprocess.run", return_value=completed
                    ) as run_mock:
                        uc1.main()

                    self.assertEqual(run_mock.call_count, 1)
                    self.assertTrue(output_dir.is_dir())

    def test_patched_run_finetune_rejects_fractional_epochs_early(self):
        script = REPO / "examples" / "run_finetune.py"
        self.assertTrue(script.is_file(), str(script))
        for epochs in ("0", "-1", "0.01", "0.5", "1.5", "nan", "inf"):
            with self.subTest(epochs=epochs):
                with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
                    root = Path(tmp)
                    cmd = [
                        str(PY36), str(script),
                        "--model_type", "dna",
                        "--tokenizer_name", str(root / "missing-tokenizer"),
                        "--model_name_or_path", str(root / "missing-model"),
                        "--task_name", "dnaprom",
                        "--do_train",
                        "--data_dir", str(root / "missing-data"),
                        "--output_dir", str(root / "output"),
                        "--num_train_epochs", epochs,
                    ]
                    completed = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        universal_newlines=True,
                        timeout=60,
                    )
                    combined = completed.stdout + completed.stderr
                    self.assertNotEqual(completed.returncode, 0)
                    self.assertIn("num_train_epochs", combined)
                    self.assertIn("whole number >= 1", combined)
                    self.assertNotIn("finish loading model", combined)
                    self.assertNotIn("ZeroDivisionError", combined)

    def test_max_steps_override_does_not_validate_unused_epoch_count(self):
        script = REPO / "examples" / "run_finetune.py"
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
            root = Path(tmp)
            cmd = [
                str(PY36), str(script),
                "--model_type", "dna",
                "--tokenizer_name", str(root / "missing-tokenizer"),
                "--model_name_or_path", str(root / "missing-model"),
                "--task_name", "dnaprom",
                "--do_train",
                "--data_dir", str(root / "missing-data"),
                "--output_dir", str(root / "output"),
                "--num_train_epochs", "1.5",
                "--max_steps", "10",
            ]
            completed = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=60,
            )
            combined = completed.stdout + completed.stderr
            self.assertNotEqual(completed.returncode, 0)
            self.assertNotIn("whole number >= 1", combined)


class PatchBundleTests(unittest.TestCase):
    def test_patch_bundle_upgrades_pristine_checkout_and_contains_fixes(self):
        patches = [
            PROJECT_ROOT / "patches/dnabert-usecase-fixes.patch",
            PROJECT_ROOT / "patches/dnabert-p2-fixes.patch",
            PROJECT_ROOT / "patches/dnabert-maxsteps-fix.patch",
        ]
        setup = (PROJECT_ROOT / "quick_setup.sh").read_text()
        first = setup.index("dnabert-usecase-fixes.patch")
        second = setup.index("dnabert-p2-fixes.patch")
        self.assertLess(first, second)

        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
            clone = Path(tmp) / "DNABERT"
            subprocess.check_call(
                ["git", "clone", "--no-hardlinks", str(REPO), str(clone)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # This sequence also simulates upgrading an installation that has
            # only the original patch.
            for patch in patches:
                subprocess.check_call(
                    ["git", "-C", str(clone), "apply", str(patch)]
                )

            finetune = (clone / "examples/run_finetune.py").read_text()
            snp = (clone / "SNP/SNP.py").read_text()
            self.assertIn("args.do_train and args.max_steps <= 0", finetune)
            self.assertIn("def max_steps_reached", finetune)
            self.assertIn(
                "--num_train_epochs must be a whole number >= 1",
                finetune,
            )
            self.assertIn("sep='\\t', index=False", snp)
            reverse = subprocess.run(
                [
                    "git", "-C", str(clone),
                    "apply", "--reverse", "--check", str(patches[1]),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            self.assertEqual(reverse.returncode, 0, reverse.stderr)


class SnpOutputSchemaTests(unittest.TestCase):
    def test_patched_snp_writes_exact_seven_column_schema(self):
        script = REPO / "SNP" / "SNP.py"
        self.assertTrue(script.is_file(), str(script))
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
            root = Path(tmp)
            orig_file = root / "orig.tsv"
            mut_file = root / "mut.tsv"
            orig_pred = root / "orig.npy"
            mut_pred = root / "mut.npy"
            output_dir = root / "output"
            output_dir.mkdir()
            orig_file.write_text("sequence\tlabel\nAAA CCC\t0\n")
            mut_file.write_text("sequence\tlabel\tindex\nAAA TCC\t0\t0\n")
            np.save(str(orig_pred), np.array([0.2], dtype=np.float32))
            np.save(str(mut_pred), np.array([0.3], dtype=np.float32))

            cmd = [
                str(PY36), str(script),
                "--orig_seq_file", str(orig_file),
                "--orig_pred_file", str(orig_pred),
                "--mut_seq_file", str(mut_file),
                "--mut_pred_file", str(mut_pred),
                "--save_file_dir", str(output_dir),
            ]
            completed = subprocess.run(
                cmd,
                cwd=str(script.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=60,
            )
            self.assertEqual(
                completed.returncode, 0, completed.stdout + completed.stderr
            )
            with (output_dir / "mutations.tsv").open(newline="") as handle:
                rows = list(csv.reader(handle, delimiter="\t"))
            self.assertEqual(
                rows[0],
                [
                    "idx",
                    "orig_seq",
                    "orig_pred",
                    "mut_seq",
                    "mut_pred",
                    "diff",
                    "logOR",
                ],
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[1]), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
