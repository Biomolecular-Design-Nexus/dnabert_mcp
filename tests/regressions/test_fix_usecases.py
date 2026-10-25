#!/usr/bin/env python3
"""Regression tests for BUG-DNABERT-021..026 use-case fixes."""

import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = PROJECT_ROOT / "examples"
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/usecase-fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXAMPLES_DIR))


def make_model_dir(root):
    model_dir = Path(root) / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
    (model_dir / "pytorch_model.bin").write_bytes(b"stub")
    return model_dir


def make_data_dir(root, rows=5):
    data_dir = Path(root) / "data"
    data_dir.mkdir()
    sequences = ["AAAAAA", "AAAAAT", "AAAATT", "AAATTT", "AATTTT"][:rows]
    records = [
        {"sequence": sequence, "label": index % 2}
        for index, sequence in enumerate(sequences)
    ]
    frame = pd.DataFrame(records)
    frame.to_csv(data_dir / "dev.tsv", sep="\t", index=False)
    frame.to_csv(data_dir / "train.tsv", sep="\t", index=False)
    return data_dir


def strict_python36_run(command, *args, **kwargs):
    if "capture_output" in kwargs:
        raise TypeError(
            "__init__() got an unexpected keyword argument 'capture_output'"
        )
    return subprocess.CompletedProcess(command, 0, "", "")


class WrapperCompatibilityTests(unittest.TestCase):
    def test_python36_subprocess_helper_executes_real_command(self):
        from usecase_utils import run_command

        result = run_command(
            [sys.executable, "-c", "import sys; print(sys.version_info[0])"]
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "3")

    def test_use_case_1_accepts_successful_subprocess_without_capture_output(self):
        from use_case_1_finetune_promoter import main as use_case_main

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            model_dir = make_model_dir(tmp)
            data_dir = make_data_dir(tmp)
            output_dir = Path(tmp) / "ft_output"
            argv = [
                "use_case_1_finetune_promoter.py",
                "--model_path", str(model_dir),
                "--data_dir", str(data_dir),
                "--output_dir", str(output_dir),
                "--num_train_epochs", "1",
                "--n_process", "1",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch(
                "subprocess.run", side_effect=strict_python36_run
            ):
                use_case_main()

    def test_use_case_2_to_4_accept_compatible_subprocess_call(self):
        import use_case_2_predict_sequences as uc2
        import use_case_3_attention_visualization as uc3
        import use_case_4_motif_analysis as uc4

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            model_dir = make_model_dir(tmp)
            data_dir = make_data_dir(tmp)
            uc2_output = Path(tmp) / "prediction"
            uc3_output = Path(tmp) / "attention"
            uc4_output = Path(tmp) / "motifs"
            calls = [
                (
                    uc2.main,
                    [
                        "use_case_2_predict_sequences.py",
                        "--model_path", str(model_dir),
                        "--data_dir", str(data_dir),
                        "--output_dir", str(uc2_output),
                    ],
                    {
                        "analyze_predictions": mock.Mock(return_value=pd.DataFrame()),
                    },
                ),
                (
                    uc3.main,
                    [
                        "use_case_3_attention_visualization.py",
                        "--model_path", str(model_dir),
                        "--data_dir", str(data_dir),
                        "--output_dir", str(uc3_output),
                    ],
                    {
                        "analyze_attention_scores": mock.Mock(return_value={}),
                        "generate_summary_report": mock.Mock(return_value={}),
                    },
                ),
                (
                    uc4.main,
                    [
                        "use_case_4_motif_analysis.py",
                        "--data_dir", str(data_dir),
                        "--predict_dir", str(model_dir),
                        "--output_dir", str(uc4_output),
                    ],
                    {
                        "analyze_motif_results": mock.Mock(return_value=([], [])),
                        "create_motif_summary_report": mock.Mock(return_value=None),
                    },
                ),
            ]
            for module_main, argv, patches in calls:
                with self.subTest(script=argv[0]):
                    with mock.patch.object(sys, "argv", argv), mock.patch(
                        "subprocess.run", side_effect=strict_python36_run
                    ):
                        module = sys.modules[module_main.__module__]
                        with mock.patch.multiple(module, **patches):
                            module_main()

    def test_use_case_5_mutate_dispatch_is_python36_compatible_and_uses_repo_cwd(self):
        import use_case_5_genomic_variants as uc5

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            data_dir = make_data_dir(tmp)
            output_dir = Path(tmp) / "variants"
            output_dir.mkdir()
            mutation_dir = output_dir / "mutations"
            mutation_dir.mkdir()
            (mutation_dir / "dev.tsv").write_text("sequence\tlabel\tindex\nAAAAAA\t0\t0\n")
            mutation_file = Path(tmp) / "mutations.tsv"
            mutation_file.write_text("0\t0\t1\tT\n")
            args = Namespace(
                data_file=str(data_dir / "dev.tsv"),
                output_dir=str(output_dir),
                kmer=6,
            )
            captured = {}

            def fake_run(command, *run_args, **kwargs):
                captured.update(kwargs)
                return subprocess.CompletedProcess(command, 0, "", "")

            with mock.patch("subprocess.run", side_effect=fake_run):
                result = uc5.run_mutation_script(args, str(mutation_file))

            self.assertEqual(result, str(mutation_dir))
            self.assertTrue(Path(captured["cwd"]).name == "SNP")


class TokenizerContractTests(unittest.TestCase):
    def test_wrapper_commands_use_local_model_tokenizer(self):
        import use_case_1_finetune_promoter as uc1
        import use_case_2_predict_sequences as uc2
        import use_case_3_attention_visualization as uc3

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            model_dir = make_model_dir(tmp)
            data_dir = make_data_dir(tmp)
            args1 = Namespace(
                kmer=6, model_path=str(model_dir), config_path=None,
                data_dir=str(data_dir), max_seq_length=100,
                per_gpu_eval_batch_size=2, per_gpu_train_batch_size=2,
                learning_rate=2e-4, num_train_epochs=1,
                output_dir=str(Path(tmp) / "output1"), logging_steps=1,
                save_steps=1, warmup_percent=0.1, hidden_dropout_prob=0.1,
                weight_decay=0.01, n_process=1, evaluate_during_training=False,
                overwrite_output=False, fp16=False,
            )
            args2 = Namespace(
                kmer=6, model_path=str(model_dir), data_dir=str(data_dir),
                max_seq_length=100, output_dir=str(Path(tmp) / "output2"),
                per_gpu_pred_batch_size=2, n_process=1, fp16=False,
            )
            args3 = Namespace(
                kmer=6, model_path=str(model_dir), data_dir=str(data_dir),
                visualize_data_dir=str(data_dir), max_seq_length=100,
                output_dir=str(Path(tmp) / "output3"), visualize_models="6",
                per_gpu_pred_batch_size=2, n_process=1, fp16=False,
            )
            for command in (
                uc1.build_command(args1),
                uc2.build_command(args2),
                uc3.build_command(args3),
            ):
                with self.subTest(command=command[1:3]):
                    self.assertTrue(Path(command[0]).is_absolute())
                    tokenizer_index = command.index("--tokenizer_name") + 1
                    self.assertEqual(
                        Path(command[tokenizer_index]).resolve(),
                        model_dir.resolve(),
                    )


class ResultAnalysisTests(unittest.TestCase):
    def test_prediction_analysis_accepts_1d_probabilities_and_header(self):
        import use_case_2_predict_sequences as uc2

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            data_dir = make_data_dir(tmp, rows=3)
            prediction_dir = Path(tmp) / "prediction"
            prediction_dir.mkdir()
            np.save(prediction_dir / "pred_results.npy", np.array([0.2, 0.7, 0.4]))
            result = uc2.analyze_predictions(str(prediction_dir), str(data_dir))
            self.assertIsNotNone(result)
            self.assertEqual(len(result), 3)
            self.assertEqual(result["predicted_label"].tolist(), [0, 1, 0])
            self.assertTrue((prediction_dir / "detailed_predictions.csv").is_file())

    def test_attention_analysis_accepts_atten_npy(self):
        import use_case_3_attention_visualization as uc3

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            data_dir = make_data_dir(tmp, rows=3)
            prediction_dir = Path(tmp) / "attention"
            prediction_dir.mkdir()
            np.save(prediction_dir / "atten.npy", np.ones((3, 100)))
            result = uc3.analyze_attention_scores(
                str(prediction_dir), str(data_dir)
            )
            self.assertIsNotNone(result)
            self.assertEqual(result["attention_shape"], [3, 100])

    def test_attention_summary_does_not_count_tsv_header_as_sequence(self):
        import use_case_3_attention_visualization as uc3

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            data_dir = make_data_dir(tmp, rows=3)
            output_dir = Path(tmp) / "attention"
            output_dir.mkdir()
            summary = uc3.generate_summary_report(
                str(output_dir), str(data_dir)
            )
            self.assertEqual(summary["total_sequences"], 3)
            self.assertEqual(summary["positive_samples"], 1)
            self.assertEqual(summary["negative_samples"], 2)


class VariantAndDependencyTests(unittest.TestCase):
    def test_default_mutation_fixture_uses_five_real_sequences(self):
        import use_case_5_genomic_variants as uc5

        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            sequences = ["A" * 30 for _ in range(5)]
            pd.DataFrame(
                {"sequence": sequences, "label": [0, 1, 0, 1, 0]}
            ).to_csv(data_dir / "dev.tsv", sep="\t", index=False)
            output_dir = Path(tmp) / "output"
            output_dir.mkdir()
            result = uc5.create_mutation_file(
                str(data_dir / "dev.tsv"), str(output_dir)
            )
            rows = Path(result).read_text().splitlines()
            self.assertEqual(len(rows), 300)
            self.assertEqual(
                sorted({int(row.split("\t")[0]) for row in rows}),
                [0, 1, 2, 3, 4],
            )

    def test_requirements_declare_motif_dependencies(self):
        requirements = (PROJECT_ROOT / "requirements-py36.txt").read_text()
        self.assertIn("statsmodels==0.12.2", requirements)
        self.assertIn("pyahocorasick==1.4.4", requirements)

    def test_motif_filter_returns_empty_for_no_candidate_motifs(self):
        motif_dir = PROJECT_ROOT / "repo/DNABERT/motif"
        sys.path.insert(0, str(motif_dir))
        import motif_utils

        self.assertEqual(
            motif_utils.filter_motifs(
                ["AAAAAA"], ["AAAAAT"], [], cutoff=1.0
            ),
            [],
        )

    def test_pinned_dnabert_patch_bundle_is_applicable_and_wired_into_setup(self):
        patches = [
            PROJECT_ROOT / "patches/dnabert-usecase-fixes.patch",
            PROJECT_ROOT / "patches/dnabert-p2-fixes.patch",
            PROJECT_ROOT / "patches/dnabert-maxsteps-fix.patch",
        ]
        setup = (PROJECT_ROOT / "quick_setup.sh").read_text()
        self.assertIn("git -C repo/DNABERT apply", setup)
        for name in (
            "dnabert-usecase-fixes.patch",
            "dnabert-p2-fixes.patch",
            "dnabert-maxsteps-fix.patch",
        ):
            self.assertIn(name, setup)

        repo = PROJECT_ROOT / "repo/DNABERT"
        self.assertTrue(repo.is_dir())
        for patch in patches:
            with self.subTest(patch=patch.name):
                self.assertTrue(patch.is_file())
                apply_check = subprocess.run(
                    ["git", "-C", str(repo), "apply", "--check", str(patch)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                )
                reverse_check = subprocess.run(
                    ["git", "-C", str(repo), "apply", "--reverse", "--check", str(patch)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                )
                self.assertTrue(
                    apply_check.returncode == 0
                    or reverse_check.returncode == 0,
                    apply_check.stderr + reverse_check.stderr,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
