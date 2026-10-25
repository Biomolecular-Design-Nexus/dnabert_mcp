#!/usr/bin/env python3
"""Regression tests for BUG-DNABERT-029 max-steps termination."""

import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO = Path(
    os.environ.get("DNABERT_TEST_REPO", str(PROJECT_ROOT / "repo" / "DNABERT"))
)
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/max-steps-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)


def load_run_finetune():
    path = REPO / "examples" / "run_finetune.py"
    spec = importlib.util.spec_from_file_location("dnabert_run_finetune", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MaxStepsContractTests(unittest.TestCase):
    def test_inclusive_terminal_step_helper(self):
        module = load_run_finetune()
        self.assertTrue(
            hasattr(module, "max_steps_reached"),
            "pinned run_finetune.py lacks max_steps_reached",
        )
        self.assertFalse(module.max_steps_reached(1, -1))
        self.assertFalse(module.max_steps_reached(0, 1))
        self.assertTrue(module.max_steps_reached(1, 1))
        self.assertFalse(module.max_steps_reached(2, 3))
        self.assertTrue(module.max_steps_reached(3, 3))
        self.assertTrue(module.max_steps_reached(4, 3))

    def test_synthetic_training_loop_stops_at_exact_max_steps(self):
        module = load_run_finetune()
        self.assertTrue(
            hasattr(module, "max_steps_reached"),
            "pinned run_finetune.py lacks max_steps_reached",
        )
        for max_steps in (1, 3):
            with self.subTest(max_steps=max_steps):
                steps = []
                global_step = 0
                while len(steps) < 10:
                    global_step += 1
                    steps.append(global_step)
                    if module.max_steps_reached(global_step, max_steps):
                        break
                self.assertEqual(steps, list(range(1, max_steps + 1)))

    def test_all_train_termination_checks_use_configured_max_steps(self):
        source = (REPO / "examples/run_finetune.py").read_text()
        tree = ast.parse(source, filename=str(REPO / "examples/run_finetune.py"))
        train_defs = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "train"
        ]
        self.assertEqual(len(train_defs), 1)
        calls = [
            node
            for node in ast.walk(train_defs[0])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "max_steps_reached"
        ]
        self.assertEqual(len(calls), 4)
        for call in calls:
            self.assertEqual(len(call.args), 2)
            self.assertIsInstance(call.args[0], ast.Name)
            self.assertEqual(call.args[0].id, "global_step")
            max_steps_arg = call.args[1]
            self.assertIsInstance(max_steps_arg, ast.Attribute)
            self.assertEqual(max_steps_arg.attr, "max_steps")
            self.assertIsInstance(max_steps_arg.value, ast.Name)
            self.assertEqual(max_steps_arg.value.id, "args")

    def test_batch_loop_checks_max_steps_before_continue_paths(self):
        source = (REPO / "examples/run_finetune.py").read_text()
        tree = ast.parse(source, filename=str(REPO / "examples/run_finetune.py"))
        train_def = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "train"
        )
        batch_loops = [
            node
            for node in ast.walk(train_def)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Tuple)
            and len(node.target.elts) == 2
            and isinstance(node.target.elts[0], ast.Name)
            and node.target.elts[0].id == "step"
        ]
        self.assertEqual(len(batch_loops), 1)
        first_statement = batch_loops[0].body[0]
        self.assertIsInstance(first_statement, ast.If)
        check = first_statement.test
        self.assertIsInstance(check, ast.Call)
        self.assertEqual(check.func.id, "max_steps_reached")
        self.assertEqual(check.args[0].id, "global_step")
        self.assertIsInstance(check.args[1], ast.Attribute)
        self.assertEqual(check.args[1].attr, "max_steps")

    def test_patch_bundle_applies_max_steps_increment_last(self):
        patch_names = [
            "dnabert-usecase-fixes.patch",
            "dnabert-p2-fixes.patch",
            "dnabert-maxsteps-fix.patch",
        ]
        patches = [PROJECT_ROOT / "patches" / name for name in patch_names]
        setup = (PROJECT_ROOT / "quick_setup.sh").read_text()
        positions = []
        for patch in patches:
            self.assertTrue(patch.is_file(), str(patch))
            positions.append(setup.index(patch.name))
        self.assertEqual(positions, sorted(positions))

        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as tmp:
            clone = Path(tmp) / "DNABERT"
            subprocess.check_call(
                ["git", "clone", "--no-hardlinks", str(REPO), str(clone)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for patch in patches:
                subprocess.check_call(
                    ["git", "-C", str(clone), "apply", str(patch)]
                )
            source = (clone / "examples/run_finetune.py").read_text()
            self.assertIn("def max_steps_reached", source)
            self.assertEqual(
                source.count("if max_steps_reached(global_step"), 4
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
