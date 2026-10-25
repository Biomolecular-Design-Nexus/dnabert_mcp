"""Deterministic run provenance for DNABERT embedding outputs."""

import hashlib
from pathlib import Path


PINNED_MODEL_SHA256 = (
    "e1688c3a3f881daff02a42b487e04612c4ec9ef33f1f02fa5f4e67d7b9865ca9"
)
PINNED_MODEL_REVISION = "c56e67ea5827e0ddc67ef059addcf71569b1216e"
PINNED_MODEL_SOURCE = "https://huggingface.co/zhihan1996/DNA_bert_6"
TOKENIZER_FILES = (
    "config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def sha256_file(path, chunk_size=1024 * 1024):
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_tokenizer_directory(path):
    """Hash a tokenizer directory in a stable file order."""
    path = Path(path)
    files = []
    composite = hashlib.sha256()
    for name in TOKENIZER_FILES:
        file_path = path / name
        if not file_path.is_file():
            continue
        file_digest = sha256_file(file_path)
        files.append(
            {
                "name": name,
                "size": file_path.stat().st_size,
                "sha256": file_digest,
            }
        )
        composite.update(name.encode("utf-8"))
        composite.update(b"\0")
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                composite.update(chunk)
    if not files:
        raise FileNotFoundError(f"No tokenizer files found in {path}")
    return {
        "path": str(path.resolve()),
        "sha256": composite.hexdigest(),
        "files": files,
    }


def build_provenance(
    input_file,
    model_path,
    tokenizer_path,
    device,
    mode,
    processing_time_seconds,
    model_revision=None,
    model_source=None,
):
    """Build the common provenance record persisted by both scripts."""
    if mode not in ("full", "estimate_only"):
        raise ValueError(f"Unsupported provenance mode: {mode}")

    input_path = Path(input_file).resolve()
    model_path = Path(model_path).resolve()
    provenance = {
        "schema_version": 1,
        "mode": mode,
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
        },
        "model": {
            "path": str(model_path),
            "sha256": None,
            "revision": None,
            "source": None,
            "pinned": False,
        },
        "tokenizer": {
            "path": None,
            "sha256": None,
            "files": [],
        },
        "device": str(device),
        "processing_time_seconds": round(float(processing_time_seconds), 6),
    }

    if mode == "estimate_only":
        return provenance

    weights_path = model_path / "pytorch_model.bin"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model_sha256 = sha256_file(weights_path)
    pinned = model_sha256 == PINNED_MODEL_SHA256
    provenance["model"].update(
        {
            "sha256": model_sha256,
            "revision": PINNED_MODEL_REVISION if pinned else model_revision,
            "source": PINNED_MODEL_SOURCE if pinned else model_source,
            "pinned": pinned,
        }
    )
    if tokenizer_path is None:
        raise ValueError("Tokenizer path is required for a full run")
    provenance["tokenizer"] = hash_tokenizer_directory(tokenizer_path)
    return provenance
