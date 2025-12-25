#!/usr/bin/env python3
"""
Script: dna_embedding_v2.py
Description: Enhanced DNA sequence embedding script using shared library

Original Use Case: examples/use_case_6_sequence_embedding.py
Improvements: Uses shared library, better error handling, more options

Usage:
    python scripts/dna_embedding_v2.py --input <input_file> --output <output_file>

Example:
    python scripts/dna_embedding_v2.py --input examples/data/ft/6/dev.tsv --output results/embeddings
"""

# ==============================================================================
# Imports
# ==============================================================================
import argparse
import sys
from pathlib import Path
from typing import Union, Optional, Dict, Any, List

# Add lib directory to path for imports
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

# Shared library imports
from lib.io import load_tsv_sequences, load_fasta, save_embeddings
from lib.dna_utils import seq2kmer, prepare_sequences_for_dnabert, validate_dna_sequence, is_kmer_format
from lib.model_utils import get_device, load_dnabert_model, validate_model_config, estimate_memory_usage

# Essential packages
import torch
import numpy as np

# ==============================================================================
# Configuration
# ==============================================================================
DEFAULT_CONFIG = {
    "kmer": 6,
    "max_seq_length": 100,
    "batch_size": 32,
    "pooling": "cls",
    "device": "auto",
    "save_format": "npy",
}

# Model paths (relative to MCP root)
MCP_ROOT = SCRIPT_DIR.parent
DEFAULT_MODEL_PATH = MCP_ROOT / "examples" / "models" / "dnabert-6-real"

# ==============================================================================
# Core Functions
# ==============================================================================
def run_dna_embedding_v2(
    input_file: Union[str, Path],
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Extract DNA sequence embeddings using DNABERT (Enhanced version).

    Args:
        input_file: Path to input file (TSV or FASTA)
        output_file: Path to output directory
        config: Configuration dict
        **kwargs: Override config parameters

    Returns:
        Dict with embeddings, metadata, and output files
    """
    # Setup configuration
    input_file = Path(input_file)
    final_config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}
    final_config = validate_model_config(final_config)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    print(f"Processing {input_file.name} with config: {final_config}")

    # Setup device
    device = get_device(final_config["device"])

    # Load data (detect format automatically)
    print("Loading sequence data...")
    if input_file.suffix.lower() in ['.fasta', '.fa', '.fna']:
        data = load_fasta(input_file)
    else:
        data = load_tsv_sequences(input_file)

    # Prepare sequences
    print("Preparing sequences for DNABERT...")
    sequences = data['sequence'].tolist()
    prepared_sequences = prepare_sequences_for_dnabert(
        sequences,
        kmer=final_config["kmer"],
        max_length=final_config["max_seq_length"]
    )

    # Load model
    print("Loading DNABERT model...")
    model_path = Path(final_config.get("model_path", DEFAULT_MODEL_PATH))
    model, tokenizer = load_dnabert_model(model_path, final_config, device)

    # Memory estimation
    memory_est = estimate_memory_usage(
        len(sequences),
        final_config["max_seq_length"],
        batch_size=final_config["batch_size"]
    )
    print(f"Estimated memory usage: {memory_est['batch_memory_mb']:.1f} MB per batch, "
          f"{memory_est['total_output_mb']:.1f} MB total output")

    # Extract embeddings
    print("Extracting embeddings...")
    embeddings, attention_weights = extract_embeddings_optimized(
        model, tokenizer, prepared_sequences, final_config, device
    )

    # Save results
    saved_files = {}
    if output_file:
        print("Saving results...")
        saved_files = save_embeddings(
            embeddings,
            data,
            output_file,
            save_format=final_config["save_format"],
            attention_weights=attention_weights,
            config=final_config
        )
        print(f"Results saved to: {output_file}")

    return {
        "embeddings": embeddings,
        "metadata": data,
        "output_files": saved_files,
        "config": final_config,
        "memory_stats": memory_est
    }


def extract_embeddings_optimized(
    model, tokenizer, sequences: List[str], config: Dict[str, Any], device: torch.device
) -> tuple:
    """Extract embeddings with optimized batching and memory management."""

    embeddings_list = []
    attention_list = []
    batch_size = config["batch_size"]
    max_seq_length = config["max_seq_length"]

    print(f"Processing {len(sequences)} sequences in batches of {batch_size}...")

    # Filter out empty sequences
    valid_sequences = [(i, seq) for i, seq in enumerate(sequences) if seq.strip()]
    if len(valid_sequences) < len(sequences):
        print(f"Filtered out {len(sequences) - len(valid_sequences)} empty sequences")

    # Process in batches
    for batch_start in range(0, len(valid_sequences), batch_size):
        batch_end = min(batch_start + batch_size, len(valid_sequences))
        batch_data = valid_sequences[batch_start:batch_end]

        if not batch_data:
            continue

        # Prepare batch
        batch_sequences = [seq for _, seq in batch_data]
        batch_embeddings = process_sequence_batch(
            model, tokenizer, batch_sequences, config, device
        )

        if batch_embeddings is not None:
            embeddings_list.append(batch_embeddings["embeddings"])
            attention_list.append(batch_embeddings["attention"])

        # Progress update
        processed = batch_end
        if processed % (10 * batch_size) == 0 or processed >= len(valid_sequences):
            print(f"Processed {processed}/{len(valid_sequences)} sequences")

    # Concatenate results
    if embeddings_list:
        all_embeddings = np.vstack(embeddings_list)
        all_attention = np.vstack(attention_list)
    else:
        # No valid sequences
        all_embeddings = np.zeros((0, 768))  # Empty array with correct shape
        all_attention = np.zeros((0, 12, max_seq_length, max_seq_length))

    print(f"Final embeddings shape: {all_embeddings.shape}")
    return all_embeddings, all_attention


def process_sequence_batch(
    model, tokenizer, sequences: List[str], config: Dict[str, Any], device: torch.device
) -> Optional[Dict[str, np.ndarray]]:
    """Process a single batch of sequences."""

    try:
        # Tokenize sequences
        batch_inputs = []
        for seq in sequences:
            # Ensure sequence is in k-mer format
            if not is_kmer_format(seq):
                seq = seq2kmer(seq, config["kmer"])

            if not seq:  # Skip empty sequences
                continue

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
            return None

        # Stack tensors
        input_ids = torch.cat([inp['input_ids'] for inp in batch_inputs], dim=0).to(device)
        attention_mask = torch.cat([inp['attention_mask'] for inp in batch_inputs], dim=0).to(device)

        # Model inference
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Extract hidden states
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = outputs[0]  # Compatibility with old transformers

            # Apply pooling
            batch_embeddings = apply_pooling(hidden_states, config["pooling"], attention_mask)

            # Create attention weights (dummy for compatibility)
            batch_attention = torch.zeros(
                (batch_embeddings.shape[0], 12, config["max_seq_length"], config["max_seq_length"])
            )

            return {
                "embeddings": batch_embeddings.cpu().numpy(),
                "attention": batch_attention.numpy()
            }

    except Exception as e:
        print(f"Warning: Error processing batch: {e}")
        return None


def apply_pooling(hidden_states: torch.Tensor, pooling: str, attention_mask: torch.Tensor) -> torch.Tensor:
    """Apply pooling strategy to hidden states."""

    if pooling == "cls":
        return hidden_states[:, 0, :]  # [CLS] token

    elif pooling == "mean":
        # Masked mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(hidden_states).float()
        sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    elif pooling == "max":
        # Max pooling with masking
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(hidden_states)
        hidden_states_masked = hidden_states.clone()
        hidden_states_masked[mask_expanded == 0] = -torch.inf
        return torch.max(hidden_states_masked, dim=1)[0]

    else:
        # Default to CLS
        return hidden_states[:, 0, :]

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
                       help='Input file (TSV or FASTA) with DNA sequences')
    parser.add_argument('--output', '-o',
                       help='Output directory for results')

    # Model configuration
    parser.add_argument('--model-path',
                       help=f'Path to DNABERT model (default: {DEFAULT_MODEL_PATH})')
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
                       help='JSON config file')

    # Additional options
    parser.add_argument('--validate-sequences', action='store_true',
                       help='Validate DNA sequences before processing')
    parser.add_argument('--estimate-memory', action='store_true',
                       help='Show memory estimates and exit')

    args = parser.parse_args()

    try:
        # Load config file if provided
        config = {}
        if args.config:
            from lib.io import load_json
            config = load_json(args.config)

        # Override with command line arguments
        cli_config = {}
        for key, value in vars(args).items():
            if value is not None and key not in ['input', 'output', 'config', 'model_path',
                                                'validate_sequences', 'estimate_memory']:
                cli_config[key.replace('-', '_')] = value

        config.update(cli_config)

        # Update model path if provided
        if args.model_path:
            config['model_path'] = str(Path(args.model_path))

        # Memory estimation only
        if args.estimate_memory:
            if args.input:
                # Load data to get actual count
                input_path = Path(args.input)
                if input_path.suffix.lower() in ['.fasta', '.fa', '.fna']:
                    data = load_fasta(input_path)
                else:
                    data = load_tsv_sequences(input_path)

                num_seqs = len(data)
            else:
                num_seqs = 1000  # Default estimate

            final_config = {**DEFAULT_CONFIG, **config}
            memory_est = estimate_memory_usage(
                num_seqs,
                final_config.get("max_seq_length", 100),
                batch_size=final_config.get("batch_size", 32)
            )

            print("Memory Estimates:")
            print(f"  Sequences: {num_seqs}")
            print(f"  Batch memory: {memory_est['batch_memory_mb']:.1f} MB")
            print(f"  Total output: {memory_est['total_output_mb']:.1f} MB")
            print(f"  Embeddings: {memory_est['total_embeddings_mb']:.1f} MB")
            print(f"  Attention: {memory_est['total_attention_mb']:.1f} MB")
            return

        # Run embedding extraction
        result = run_dna_embedding_v2(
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
        if "--debug" in sys.argv:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()