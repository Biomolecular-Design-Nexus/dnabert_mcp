#!/usr/bin/env python3
"""Download the pinned DNABERT-6 model with mandatory checksum verification."""

import hashlib
import os
import sys
from pathlib import Path

import requests


MODEL_REVISION = "c56e67ea5827e0ddc67ef059addcf71569b1216e"
MODEL_FILES = {
    ".gitattributes": "fa057bb09b78fe6d33af5a01440be5e8c881cd8055de35ee5588ea759cf57bfc",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "config.json": "4263c6ae1df85a5d119bad7636a0a7701c17ad2bdd110a3bbbc801a5c5e6bd88",
    "configuration_bert.py": "703fe5ca1034c04d5fb0064c23f909d0b34339b2e0c83f6503eeeb9b5ff9d78c",
    "dnabert_layer.py": "40e2d82fdb296c87f944427225e9012bb4b25bfb1b5614d2e66ec79c2078a344",
    "pytorch_model.bin": "e1688c3a3f881daff02a42b487e04612c4ec9ef33f1f02fa5f4e67d7b9865ca9",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "ec70da9a619641c3b56e62cb949b8a07f2fdafdb8389b2c72649fb235a5580b3",
    "vocab.txt": "d8f61c247fc10f9b8c7f6baf4d31876f30076d4aaf9f31ff47b9e68badd62e61",
}
DEFAULT_TIMEOUT = (20, 120)
DEFAULT_MODEL_DIR = Path("examples/models/dnabert-6-real")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url, local_path, expected_sha256=None, timeout=DEFAULT_TIMEOUT):
    """Download atomically and verify the expected checksum."""
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.is_file() and expected_sha256:
        if _sha256(local_path) == expected_sha256:
            print(f"Using verified file: {local_path}")
            return True

    temporary = local_path.with_name(local_path.name + ".part")
    for attempt in range(2):
        try:
            response = requests.get(
                url, stream=True, timeout=timeout, allow_redirects=True
            )
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            if expected_sha256 and _sha256(temporary) != expected_sha256:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
                print(f"Checksum mismatch for {url}", file=sys.stderr)
                return False
            temporary.replace(local_path)
            return True
        except Exception as exc:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            print(
                f"Download attempt {attempt + 1} failed for {url}: {exc}",
                file=sys.stderr,
            )
    return False


def try_download_real_model():
    """Download all pinned model files."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    base_url = (
        f"{endpoint}/zhihan1996/DNA_bert_6/resolve/{MODEL_REVISION}/"
    )
    success = True
    for filename, expected_sha256 in MODEL_FILES.items():
        target = DEFAULT_MODEL_DIR / filename
        print(f"Downloading {filename}...")
        if not download_file(
            base_url + filename,
            target,
            expected_sha256=expected_sha256,
            timeout=DEFAULT_TIMEOUT,
        ):
            success = False
            break
    if not success:
        print("Failed to download the pinned DNABERT-6 model", file=sys.stderr)
        return None
    print(f"Downloaded verified DNABERT-6 model to {DEFAULT_MODEL_DIR}")
    return str(DEFAULT_MODEL_DIR)


def main():
    print(
        f"Downloading DNABERT-6 revision {MODEL_REVISION} from "
        f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}"
    )
    model_path = try_download_real_model()
    if model_path is None:
        print("No model was installed. No random test model was created.", file=sys.stderr)
        return 1
    print(f"Success! Use --model-path {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
