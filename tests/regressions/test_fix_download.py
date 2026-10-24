#!/usr/bin/env python3
"""Regression tests for model download integrity and failure behavior."""

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_TMP = Path("/data1024/macromnex/tmp/dnabert_mcp/fix-tests")
TEST_TMP.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "download_model_under_test", PROJECT_ROOT / "download_model.py"
)
download_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_model)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=8192):
        yield self.payload


class DownloadModelTests(unittest.TestCase):
    def test_main_fails_when_real_model_unavailable(self):
        with mock.patch.object(
            download_model, "try_download_real_model", return_value=None
        ), mock.patch.object(
            download_model, "create_minimal_model", return_value="/tmp/fake", create=True
        ):
            exit_code = download_model.main()
        self.assertNotEqual(exit_code, 0)

    def test_download_file_verifies_checksum_and_uses_timeout(self):
        payload = b"model-bytes"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            target = Path(tmp) / "model.bin"
            with mock.patch.object(
                download_model.requests, "get", return_value=FakeResponse(payload)
            ) as get:
                ok = download_model.download_file(
                    "https://example.invalid/model.bin",
                    target,
                    expected_sha256=expected,
                    timeout=5,
                )
            self.assertTrue(ok)
            self.assertEqual(target.read_bytes(), payload)
            self.assertIsNotNone(get.call_args.kwargs.get("timeout"))

    def test_checksum_mismatch_does_not_commit_file(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            target = Path(tmp) / "model.bin"
            with mock.patch.object(
                download_model.requests, "get", return_value=FakeResponse(b"wrong")
            ):
                ok = download_model.download_file(
                    "https://example.invalid/model.bin",
                    target,
                    expected_sha256="0" * 64,
                    timeout=5,
                )
            self.assertFalse(ok)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
