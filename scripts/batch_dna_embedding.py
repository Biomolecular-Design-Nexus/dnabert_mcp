#!/usr/bin/env python3
"""Batch wrapper for dna_embedding_v2 with per-file output directories."""

import argparse
import json
from pathlib import Path

from dna_embedding_v2 import run_dna_embedding_v2
from lib.model_utils import validate_model_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-files", required=True, help="JSON list of input files")
    parser.add_argument("--output", "-o", required=True, help="Batch output directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pooling", choices=["cls", "mean", "max"], default="cls")
    parser.add_argument("--kmer", type=int, choices=[3, 4, 5, 6], default=6)
    parser.add_argument("--max-seq-length", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--validate-sequences", action="store_true", default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        input_files = json.loads(args.input_files)
        if not isinstance(input_files, list) or not input_files:
            raise ValueError("--input-files must be a non-empty JSON list")
        paths = [Path(item).resolve(strict=False) for item in input_files]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Input files not found: {missing}")

        config = validate_model_config(
            {
                "kmer": args.kmer,
                "max_seq_length": args.max_seq_length,
                "batch_size": args.batch_size,
                "pooling": args.pooling,
                "device": args.device,
                "save_format": "npy",
                "validate_sequences": args.validate_sequences,
            }
        )
        output_root = Path(args.output)
        output_root.mkdir(parents=True, exist_ok=True)
        if any(output_root.iterdir()):
            raise ValueError(f"Batch output directory is not empty: {output_root}")

        results = []
        used_names = set()
        for index, input_path in enumerate(paths):
            name = input_path.stem
            if name in used_names:
                name = f"{name}_{index}"
            used_names.add(name)
            output_dir = output_root / name
            result = run_dna_embedding_v2(
                input_file=input_path,
                output_file=output_dir,
                config=config,
            )
            results.append(
                {
                    "input_file": str(input_path),
                    "output_dir": str(output_dir),
                    "embeddings_shape": list(result["embeddings"].shape),
                    "output_files": result["output_files"],
                }
            )

        manifest = output_root / "batch_manifest.json"
        manifest.write_text(json.dumps({"status": "success", "results": results}, indent=2))
        print(json.dumps({"status": "success", "results": results}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
