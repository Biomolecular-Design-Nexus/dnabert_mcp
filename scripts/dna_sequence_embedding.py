#!/usr/bin/env python3
"""
Script: dna_sequence_embedding.py
Description: Extract DNA sequence embeddings using DNABERT for downstream ML tasks

Original Use Case: examples/use_case_6_sequence_embedding.py
Dependencies Removed: Simplified tokenization, inlined utility functions, optional analysis

Usage:
    python scripts/dna_sequence_embedding.py --input <input_file> --output <output_file>

Example:
    python scripts/dna_sequence_embedding.py --input examples/data/ft/6/dev.tsv --output results/embeddings
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import sys
import json
import time
from pathlib import Path
from typing import Union, Optional, Dict, Any, List

# Essential scientific packages
import numpy as np
import pandas as pd
import torch

from lib.config import load_embedding_config
from lib.dna_utils import prepare_sequences_for_dnabert
from lib.model_utils import resolve_tokenizer_path, validate_model_config
from lib.provenance import build_provenance

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "kmer": 6,
    "max_seq_length": 100,
    "batch_size": 32,
    "pooling": "cls",  # Options: cls, mean, max
    "device": "auto",  # Options: auto, cuda, cpu
    "save_format": "npy",  # Options: npy, csv
    "layer": -1,  # Which layer to extract embeddings from (-1 for last)
}

# Model paths (relative to MCP root)
SCRIPT_DIR = Path(__file__).parent
MCP_ROOT = SCRIPT_DIR.parent

DEFAULT_PATHS = {
    "model": MCP_ROOT / "examples" / "models" / "dnabert-6-real",
    "tokenizer_config": MCP_ROOT / "repo" / "DNABERT" / "src" / "transformers" / "dnabert-config",
    "data": MCP_ROOT / "examples" / "data"
}
REPO_SRC = MCP_ROOT / "repo" / "DNABERT" / "src"

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def seq2kmer(seq: str, k: int) -> str:
    """Convert DNA sequence to k-mer tokens. Inlined from repo."""
    if len(seq) < k:
        return ""
    kmer_list = []
    for i in range(len(seq) - k + 1):
        kmer_list.append(seq[i:i+k])
    return " ".join(kmer_list)

def load_tsv_sequences(file_path: Path) -> pd.DataFrame:
    """Load sequences from TSV file. Simplified from repo/utils."""
    try:
        data = pd.read_csv(file_path, sep='\t')

        # Validate required columns
        if 'sequence' not in data.columns:
            raise ValueError("TSV file must have 'sequence' column")

        if data['sequence'].isna().any():
            rows = (data.index[data['sequence'].isna()] + 2).tolist()
            raise ValueError(f"Missing sequence values at TSV rows: {rows[:10]}")
        data['sequence'] = data['sequence'].astype(str)

        # Create label column if missing (default to 0)
        if 'label' not in data.columns:
            data['label'] = 0

        print(f"Loaded {len(data)} sequences from {file_path.name}")

        # Basic statistics
        seq_lengths = data['sequence'].str.len()
        print(f"Sequence length stats: mean={seq_lengths.mean():.1f}, min={seq_lengths.min()}, max={seq_lengths.max()}")

        return data

    except Exception as e:
        raise RuntimeError(f"Error loading TSV file: {e}")

def save_results(embeddings: np.ndarray, metadata: pd.DataFrame,
                output_dir: Path, config: Dict[str, Any],
                attention_weights: Optional[np.ndarray] = None,
                provenance: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Save embeddings and metadata. Simplified from repo."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output_dir}")
    else:
        output_dir.mkdir(parents=True)

    saved_files = {}

    # Save embeddings
    if config["save_format"] == "npy":
        emb_file = output_dir / "embeddings.npy"
        np.save(emb_file, embeddings)
    else:  # csv
        emb_file = output_dir / "embeddings.csv"
        pd.DataFrame(embeddings).to_csv(emb_file, index=False)

    saved_files["embeddings"] = str(emb_file)

    # Save attention weights (if provided)
    if attention_weights is not None:
        att_file = output_dir / "attention_weights.npy"
        np.save(att_file, attention_weights)
        saved_files["attention"] = str(att_file)

    # Save metadata
    metadata_enhanced = metadata.copy()
    metadata_enhanced['embedding_index'] = range(len(metadata_enhanced))
    metadata_file = output_dir / "sequence_metadata.csv"
    metadata_enhanced.to_csv(metadata_file, index=False)
    saved_files["metadata"] = str(metadata_file)

    # Save parameters
    params_file = output_dir / "extraction_params.json"
    params = {
        "config": config,
        "embedding_shape": list(embeddings.shape),
        "attention_shape": list(attention_weights.shape) if attention_weights is not None else None,
        "num_sequences": len(metadata),
        "provenance": provenance,
    }
    with open(params_file, 'w') as f:
        json.dump(params, f, indent=2)
    saved_files["params"] = str(params_file)

    return saved_files

def get_device(device_arg: str) -> torch.device:
    """Setup computation device."""
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    print(f"Using device: {device}")
    return device

# ==============================================================================
# DNABERT Model Loading (with repo dependency)
# ==============================================================================
def load_dnabert_model(model_path: Path, config: Dict[str, Any], device: torch.device):
    """Load DNABERT model and tokenizer with lazy repo import."""

    # Lazy import from repo (required for DNABERT)
    repo_src = REPO_SRC
    if not repo_src.exists():
        raise RuntimeError(f"DNABERT repository not found at {repo_src}")

    sys.path.insert(0, str(repo_src))

    try:
        from transformers import BertTokenizer, BertModel, BertConfig

        # Load tokenizer
        tokenizer_path = resolve_tokenizer_path(model_path, config, repo_src)

        tokenizer = BertTokenizer.from_pretrained(
            str(tokenizer_path),
            do_lower_case=False
        )
        print(f"Loaded DNABERT-{config['kmer']} tokenizer")

        # Load model configuration
        if (model_path / "config.json").exists():
            model_config = BertConfig.from_pretrained(str(model_path))
        else:
            # Fallback configuration
            model_config = BertConfig.from_pretrained(str(tokenizer_path))

        # Load model
        model = BertModel.from_pretrained(str(model_path), config=model_config)
        model.to(device)
        model.eval()
        print(f"Loaded DNABERT model on {device}")

        return model, tokenizer

    except Exception as e:
        raise RuntimeError(f"Error loading DNABERT model: {e}")
    finally:
        # Clean up sys.path
        if str(repo_src) in sys.path:
            sys.path.remove(str(repo_src))

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_dna_embedding(
    input_file: Union[str, Path],
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Extract DNA sequence embeddings using DNABERT.

    Args:
        input_file: Path to input TSV file with sequences
        output_file: Path to save output directory (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - embeddings: Numpy array of embeddings [N, hidden_size]
            - metadata: DataFrame with sequence information
            - output_files: Dict of saved file paths (if output_file provided)
            - config: Final configuration used

    Example:
        >>> result = run_dna_embedding("data.tsv", "outputs/")
        >>> embeddings = result['embeddings']  # Shape: [N, 768]
    """
    started = time.monotonic()

    # Setup configuration
    input_file = Path(input_file)
    final_config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}
    final_config = validate_model_config(final_config)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    # Setup device
    device = get_device(final_config["device"])

    # Load data
    print("Loading sequence data...")
    data = load_tsv_sequences(input_file)

    # Load model
    print("Loading DNABERT model...")
    model_path = Path(final_config.get("model_path", DEFAULT_PATHS["model"]))
    if not model_path.exists():
        raise FileNotFoundError(f"DNABERT model not found at {model_path}")

    model, tokenizer = load_dnabert_model(model_path, final_config, device)
    tokenizer_path = resolve_tokenizer_path(model_path, final_config, REPO_SRC)

    # Extract embeddings
    print("Extracting embeddings...")
    prepared_sequences = prepare_sequences_for_dnabert(
        data['sequence'].tolist(),
        kmer=final_config["kmer"],
        max_length=final_config["max_seq_length"],
        validate=True
    )
    embeddings, attention_weights = extract_embeddings_batch(
        model, tokenizer, prepared_sequences, final_config, device
    )
    elapsed = time.monotonic() - started
    provenance = build_provenance(
        input_file=input_file,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        device=device,
        mode="full",
        processing_time_seconds=elapsed,
        model_revision=final_config.get("model_revision"),
        model_source=final_config.get("model_source"),
    )

    # Save results if output path provided
    saved_files = {}
    if output_file:
        print("Saving results...")
        saved_files = save_results(
            embeddings,
            data,
            Path(output_file),
            final_config,
            attention_weights,
            provenance,
        )
        print(f"Results saved to: {output_file}")

    return {
        "embeddings": embeddings,
        "metadata": data,
        "output_files": saved_files,
        "config": final_config,
        "provenance": provenance,
    }

def extract_embeddings_batch(
    model, tokenizer, sequences: List[str], config: Dict[str, Any], device: torch.device
) -> tuple:
    """Extract embeddings from sequences in batches."""

    embeddings_list = []
    batch_size = config["batch_size"]

    print(f"Processing {len(sequences)} sequences in batches of {batch_size}...")

    for i in range(0, len(sequences), batch_size):
        batch_sequences = sequences[i:i + batch_size]

        # Tokenize batch (handle old transformers compatibility)
        batch_inputs = []
        for seq in batch_sequences:
            if not seq:  # Skip empty sequences
                raise ValueError("Encountered an empty prepared sequence")
            encoded = tokenizer.encode_plus(
                seq,
                add_special_tokens=True,
                max_length=config["max_seq_length"],
                padding='max_length',
                truncation=True,
                return_tensors="pt"
            )
            batch_inputs.append(encoded)

        if not batch_inputs:
            continue

        # Stack batch tensors
        input_ids = torch.cat([inp['input_ids'] for inp in batch_inputs], dim=0).to(device)
        attention_mask = torch.cat([inp['attention_mask'] for inp in batch_inputs], dim=0).to(device)

        # Extract embeddings
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Get hidden states (compatibility with old transformers)
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_size]
            else:
                hidden_states = outputs[0]  # Old transformers

            # Apply pooling
            if config["pooling"] == 'cls':
                batch_embeddings = hidden_states[:, 0, :]  # [CLS] token
            elif config["pooling"] == 'mean':
                mask = attention_mask.unsqueeze(-1).expand_as(hidden_states).float()
                batch_embeddings = (hidden_states * mask).sum(dim=1) / mask.sum(
                    dim=1
                ).clamp(min=1e-9)
            elif config["pooling"] == 'max':
                mask = attention_mask.unsqueeze(-1).expand_as(hidden_states)
                masked_hidden = hidden_states.masked_fill(
                    mask == 0, -float("inf")
                )
                batch_embeddings = masked_hidden.max(dim=1)[0]
            else:
                batch_embeddings = hidden_states[:, 0, :]  # Default to CLS

            embeddings_list.append(batch_embeddings.cpu().numpy())

        # Progress update
        processed = i + len(batch_sequences)
        if processed % (10 * batch_size) == 0 or processed >= len(sequences):
            print(f"Processed {processed}/{len(sequences)} sequences")

    # Concatenate results
    all_embeddings = np.vstack(embeddings_list)

    print(f"Extracted embeddings: {all_embeddings.shape}")
    return all_embeddings, None

# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Required arguments
    parser.add_argument('--input', '-i', required=True,
                       help='Input TSV file with DNA sequences')
    parser.add_argument('--output', '-o',
                       help='Output directory for results')

    # Model configuration
    parser.add_argument('--model-path',
                       help=f'Path to DNABERT model (default: {DEFAULT_PATHS["model"]})')
    parser.add_argument('--kmer', type=int, choices=[3, 4, 5, 6],
                       help=f'K-mer size (default: {DEFAULT_CONFIG["kmer"]})')

    # Processing configuration
    parser.add_argument('--max-seq-length', type=int,
                       help=f'Maximum sequence length (default: {DEFAULT_CONFIG["max_seq_length"]})')
    parser.add_argument('--batch-size', type=int,
                       help=f'Batch size (default: {DEFAULT_CONFIG["batch_size"]})')
    parser.add_argument('--pooling', choices=['cls', 'mean', 'max'],
                       help=f'Pooling strategy (default: {DEFAULT_CONFIG["pooling"]})')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'],
                       help=f'Device to use (default: {DEFAULT_CONFIG["device"]})')
    parser.add_argument('--save-format', choices=['npy', 'csv'],
                       help=f'Output format (default: {DEFAULT_CONFIG["save_format"]})')

    # Config file
    parser.add_argument('--config', '-c',
                       help='JSON config file to load settings')
    parser.add_argument('--debug', action='store_true',
                       help='Print a full traceback when processing fails')

    args = parser.parse_args()

    # Load config file if provided
    config = {}
    if args.config:
        config = load_embedding_config(args.config)

    # Override with command line arguments
    cli_config = {}
    for key, value in vars(args).items():
        if value is not None and key not in [
            'input', 'output', 'config', 'model_path', 'debug'
        ]:
            cli_config[key.replace('-', '_')] = value

    # Update model path if provided
    if args.model_path:
        DEFAULT_PATHS["model"] = Path(args.model_path)

    config.update(cli_config)

    try:
        # Run embedding extraction
        result = run_dna_embedding(
            input_file=args.input,
            output_file=args.output,
            config=config
        )

        print(f"✅ Success! Extracted {result['embeddings'].shape[0]} embeddings")
        if result['output_files']:
            print("Output files:")
            for name, path in result['output_files'].items():
                print(f"  {name}: {path}")

        return result

    except Exception as e:
        print(f"❌ Error: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
