#!/usr/bin/env python3
"""Regression tests for quick_setup.sh without network or real installs."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)


class QuickSetupTests(unittest.TestCase):
    def create_fake_tools(self, root):
        fake_bin = root / "fakebin"
        fake_bin.mkdir()

        git = fake_bin / "git"
        git.write_text(
            "#!/bin/bash\n"
            'echo "git $*" >> "$FAKE_COMMAND_LOG"\n'
            'if [[ "$*" == *"apply --reverse --check"* ]]; then\n'
            "  exit 1\n"
            "fi\n"
            'if [ "$1" = "clone" ]; then\n'
            '  target="${@: -1}"\n'
            '  mkdir -p "$target/src"\n'
            '  printf "from setuptools import setup\\nsetup(name=\\"transformers\\", version=\\"2.5.0\\")\\n" > "$target/setup.py"\n'
            "fi\n"
            "exit 0\n"
        )
        git.chmod(0o755)

        mamba = fake_bin / "mamba"
        mamba.write_text(
            "#!/bin/bash\n"
            'echo "mamba $*" >> "$FAKE_COMMAND_LOG"\n'
            "exit 0\n"
        )
        mamba.chmod(0o755)

        for env_name in ("env", "env_py36"):
            env_bin = root / env_name / "bin"
            env_bin.mkdir(parents=True)
            pip = env_bin / "pip"
            pip.write_text(
                "#!/bin/bash\n"
                'echo "pip cwd=$PWD path=$0 args=$*" >> "$FAKE_COMMAND_LOG"\n'
                "exit 0\n"
            )
            pip.chmod(0o755)
            python = env_bin / "python"
            python.symlink_to(sys.executable)
        return fake_bin

    def prepare_repo(self, root, with_repo):
        shutil.copy2(PROJECT_ROOT / "quick_setup.sh", root / "quick_setup.sh")
        shutil.copy2(PROJECT_ROOT / "requirements-main.txt", root / "requirements-main.txt")
        shutil.copy2(PROJECT_ROOT / "requirements-py36.txt", root / "requirements-py36.txt")
        shutil.copytree(PROJECT_ROOT / "patches", root / "patches")
        if with_repo:
            repo = root / "repo" / "DNABERT"
            repo.mkdir(parents=True)
            (repo / "setup.py").write_text("from setuptools import setup\n")

    def run_setup(self, root, fake_bin):
        log = root / "commands.log"
        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
        env["FAKE_COMMAND_LOG"] = str(log)
        env["DNABERT_REPO_URL"] = "https://example.invalid/DNABERT.git"
        env["DNABERT_COMMIT"] = "deadbeef"
        completed = subprocess.run(
            ["bash", "quick_setup.sh"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return completed, log.read_text() if log.exists() else ""

    def test_existing_repo_uses_absolute_legacy_environment(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            fake_bin = self.create_fake_tools(root)
            self.prepare_repo(root, with_repo=True)
            completed, commands = self.run_setup(root, fake_bin)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("path=" + str(root / "env/bin/pip"), commands)
        self.assertIn("path=" + str(root / "env_py36/bin/pip"), commands)
        self.assertNotIn("--ignore-installed", commands)

    def test_missing_repo_is_cloned_at_pinned_commit(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            fake_bin = self.create_fake_tools(root)
            self.prepare_repo(root, with_repo=False)
            completed, commands = self.run_setup(root, fake_bin)
            self.assertTrue((root / "repo" / "DNABERT" / "setup.py").is_file())
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("git clone https://example.invalid/DNABERT.git", commands)
        self.assertIn("git -C repo/DNABERT checkout deadbeef", commands)
        self.assertIn("git -C repo/DNABERT apply", commands)
        self.assertIn("dnabert-usecase-fixes.patch", commands)
        self.assertIn("dnabert-p2-fixes.patch", commands)
        self.assertIn("dnabert-maxsteps-fix.patch", commands)


class QuickSetupPatchStateTests(unittest.TestCase):
    PINNED_COMMIT = "b6da04ec9a7d4e53efe5b33a6ce1a21c0e7ac413"

    def prepare_fixture(self, root):
        shutil.copy2(PROJECT_ROOT / "quick_setup.sh", root / "quick_setup.sh")
        shutil.copy2(
            PROJECT_ROOT / "requirements-main.txt",
            root / "requirements-main.txt",
        )
        shutil.copy2(
            PROJECT_ROOT / "requirements-py36.txt",
            root / "requirements-py36.txt",
        )
        shutil.copytree(PROJECT_ROOT / "patches", root / "patches")
        repo = root / "repo" / "DNABERT"
        repo.parent.mkdir()
        subprocess.run(
            [
                "git", "clone", "--no-hardlinks",
                str(PROJECT_ROOT / "repo" / "DNABERT"), str(repo),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for env_name in ("env", "env_py36"):
            env_bin = root / env_name / "bin"
            env_bin.mkdir(parents=True)
            (env_bin / "python").symlink_to(sys.executable)
            pip = env_bin / "pip"
            pip.write_text(
                "#!/bin/bash\n"
                'echo "pip $*" >> "$FAKE_COMMAND_LOG"\n'
                "exit 0\n"
            )
            pip.chmod(0o755)

    def run_setup(self, root):
        log = root / "commands.log"
        env = os.environ.copy()
        env["FAKE_COMMAND_LOG"] = str(log)
        env["DNABERT_COMMIT"] = self.PINNED_COMMIT
        completed = subprocess.run(
            ["bash", "quick_setup.sh"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return completed, log.read_text() if log.exists() else ""

    def test_fresh_install_and_repeated_run_are_idempotent(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            self.prepare_fixture(root)
            first, _ = self.run_setup(root)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            finetune = (root / "repo/DNABERT/examples/run_finetune.py").read_text()
            snp = (root / "repo/DNABERT/SNP/SNP.py").read_text()
            self.assertIn("args.do_train and args.max_steps <= 0", finetune)
            self.assertIn("def max_steps_reached", finetune)
            self.assertIn("sep='\\t', index=False", snp)

            second, _ = self.run_setup(root)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(second.stdout.count("already applied"), 3)

    def test_cycle3_two_patch_installation_upgrades_cleanly(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            self.prepare_fixture(root)
            for name in (
                "dnabert-usecase-fixes.patch",
                "dnabert-p2-fixes.patch",
            ):
                subprocess.run(
                    [
                        "git", "-C", str(root / "repo/DNABERT"),
                        "apply", str(root / "patches" / name),
                    ],
                    check=True,
                )
            completed, _ = self.run_setup(root)
            self.assertEqual(
                completed.returncode, 0, completed.stdout + completed.stderr
            )
            finetune = (root / "repo/DNABERT/examples/run_finetune.py").read_text()
            self.assertIn("def max_steps_reached", finetune)
            self.assertIn("max_steps_reached(global_step", finetune)

    def test_first_patch_only_installation_upgrades_cleanly(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            self.prepare_fixture(root)
            base_patch = root / "patches/dnabert-usecase-fixes.patch"
            subprocess.run(
                ["git", "-C", str(root / "repo/DNABERT"), "apply", str(base_patch)],
                check=True,
            )
            completed, _ = self.run_setup(root)
            self.assertEqual(
                completed.returncode, 0, completed.stdout + completed.stderr
            )
            finetune = (root / "repo/DNABERT/examples/run_finetune.py").read_text()
            snp = (root / "repo/DNABERT/SNP/SNP.py").read_text()
            self.assertIn("args.do_train and args.max_steps <= 0", finetune)
            self.assertIn("def max_steps_reached", finetune)
            self.assertIn("sep='\\t', index=False", snp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
