"""Configuration loading for the DNABERT embedding scripts."""

import json
from pathlib import Path


_TOP_LEVEL_KEYS = {"_description", "_source", "model", "processing", "output"}
_SECTION_KEYS = {
    "model": {"kmer", "model_path", "device"},
    "processing": {"max_seq_length", "batch_size", "pooling"},
    "output": {"save_format"},
}


def flatten_embedding_config(config):
    """Flatten the documented nested config into the scripts' flat options."""
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a JSON object")

    unknown_top = set(config) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown_top)}")

    flat = {}
    for section, allowed in _SECTION_KEYS.items():
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"Config section '{section}' must be an object")
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(
                f"Unknown keys in config section '{section}': {sorted(unknown)}"
            )
        flat.update(values)
    return flat


def load_embedding_config(path):
    """Load and flatten a JSON embedding config file."""
    with Path(path).open(encoding="utf-8") as handle:
        return flatten_embedding_config(json.load(handle))
