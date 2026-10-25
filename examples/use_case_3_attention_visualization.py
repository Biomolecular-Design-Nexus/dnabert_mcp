#!/usr/bin/env python3
"""
DNABERT Use Case 3: Attention Visualization

This script demonstrates how to generate attention visualizations from DNABERT
to understand which parts of DNA sequences the model focuses on.

Usage:
    python examples/use_case_3_attention_visualization.py --model_path ./ft_output --data_dir examples/data/ft/6 --output_dir ./visualizations

Requirements:
    - Fine-tuned DNABERT model
    - Visualization data in TSV format
    - PyTorch >= 1.7
    - Transformers library (DNABERT version)

Environment: env_py36
"""

import argparse
import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

from usecase_utils import PROJECT_ROOT, python_command, run_command

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Generate attention visualizations from DNABERT")

    # Model configuration
    parser.add_argument("--kmer", type=int, default=6,
                        help="K-mer size (3, 4, 5, or 6). Default: 6")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to fine-tuned DNABERT model directory")

    # Data configuration
    parser.add_argument("--data_dir", type=str, default="examples/data/ft/6",
                        help="Directory containing dev.tsv file for visualization")
    parser.add_argument("--visualize_data_dir", type=str,
                        help="Specific data directory for visualization (defaults to data_dir)")
    parser.add_argument("--max_seq_length", type=int, default=81,
                        help="Maximum sequence length after tokenization")

    # Visualization configuration
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for attention visualizations")
    parser.add_argument("--visualize_models", type=str,
                        help="Model identifier for visualization (defaults to kmer)")
    parser.add_argument("--per_gpu_pred_batch_size", type=int, default=16,
                        help="Batch size per GPU for visualization")

    # System
    parser.add_argument("--n_process", type=int, default=96,
                        help="Number of processes for data loading")
    parser.add_argument("--fp16", action="store_true",
                        help="Use mixed precision (requires apex)")

    return parser.parse_args()

def validate_inputs(args):
    """Validate input arguments and files."""

    # Check model path
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path not found: {args.model_path}")

    # Set default values
    if not args.visualize_data_dir:
        args.visualize_data_dir = args.data_dir

    if not args.visualize_models:
        args.visualize_models = str(args.kmer)

    # Check data directories
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    if not os.path.exists(args.visualize_data_dir):
        raise FileNotFoundError(f"Visualization data directory not found: {args.visualize_data_dir}")

    dev_file = os.path.join(args.visualize_data_dir, "dev.tsv")
    if not os.path.exists(dev_file):
        raise FileNotFoundError(f"Development file not found: {dev_file}")

    # Validate k-mer size
    if args.kmer not in [3, 4, 5, 6]:
        raise ValueError(f"Invalid k-mer size: {args.kmer}. Must be 3, 4, 5, or 6.")

    logger.info(f"Using k-mer size: {args.kmer}")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Visualization data directory: {args.visualize_data_dir}")

def build_command(args):
    """Build the DNABERT visualization command."""

    cmd_parts = [
        "--model_type", "dna",
        "--tokenizer_name", str(Path(args.model_path).resolve()),
        "--model_name_or_path", args.model_path,
        "--task_name", "dnaprom",
        "--do_visualize",
        "--visualize_data_dir", args.visualize_data_dir,
        "--visualize_models", args.visualize_models,
        "--data_dir", args.data_dir,
        "--max_seq_length", str(args.max_seq_length),
        "--per_gpu_pred_batch_size", str(args.per_gpu_pred_batch_size),
        "--output_dir", args.model_path,  # Required by the script
        "--predict_dir", args.output_dir,  # Actual output directory
        "--n_process", str(args.n_process)
    ]

    if args.fp16:
        cmd_parts.append("--fp16")

    return python_command("repo/DNABERT/examples/run_finetune.py", cmd_parts)

def analyze_attention_scores(output_dir, data_dir):
    """Analyze generated attention scores."""

    # Look for attention score files
    attention_files = []
    expected_file = Path(output_dir) / "atten.npy"
    if expected_file.is_file():
        attention_files.append(str(expected_file))
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            candidate = os.path.join(root, file)
            if candidate not in attention_files and (
                file == "atten.npy"
                or 'attention' in file.lower()
                or 'attentions' in file.lower()
            ):
                attention_files.append(candidate)

    if not attention_files:
        logger.warning("No attention files found in output directory")
        return None

    logger.info(f"Found {len(attention_files)} attention-related files:")
    for file in attention_files:
        logger.info(f"  - {file}")

    # Try to load and analyze the first attention file
    try:
        if attention_files:
            first_file = attention_files[0]
            if first_file.endswith('.npy'):
                attention_data = np.load(first_file)
                logger.info(f"Attention data shape: {attention_data.shape}")
                return {
                    "path": first_file,
                    "attention_shape": list(attention_data.shape),
                    "finite": bool(np.isfinite(attention_data).all()),
                    "nonzero": bool(np.any(attention_data != 0)),
                }
            elif first_file.endswith('.tsv') or first_file.endswith('.txt'):
                with open(first_file, 'r') as f:
                    lines = f.readlines()
                logger.info(f"Attention file contains {len(lines)} lines")
                if lines:
                    logger.info(f"Sample line: {lines[0][:100]}...")
                return {
                    "path": first_file,
                    "line_count": len(lines),
                }

    except Exception as e:
        logger.warning(f"Could not analyze attention file: {str(e)}")

def generate_summary_report(output_dir, data_dir):
    """Generate a summary report of visualization results."""

    try:
        # Load original sequences
        dev_file = os.path.join(data_dir, "dev.tsv")
        if os.path.exists(dev_file):
            data = pd.read_csv(dev_file, sep='\t')
            logger.info(f"Processed {len(data)} sequences for visualization")

            # Create summary
            summary = {
                'total_sequences': len(data),
                'positive_samples': (data['label'] == 1).sum(),
                'negative_samples': (data['label'] == 0).sum(),
                'avg_sequence_length': data['sequence'].str.len().mean(),
                'min_sequence_length': data['sequence'].str.len().min(),
                'max_sequence_length': data['sequence'].str.len().max()
            }

            # Save summary
            summary_file = os.path.join(output_dir, "visualization_summary.txt")
            with open(summary_file, 'w') as f:
                f.write("DNABERT Attention Visualization Summary\n")
                f.write("=" * 40 + "\n\n")
                for key, value in summary.items():
                    f.write(f"{key}: {value}\n")

            logger.info(f"Visualization summary saved to: {summary_file}")

            return summary

    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        return None

def main():
    args = parse_args()

    logger.info("Starting DNABERT attention visualization...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Validate inputs
        validate_inputs(args)

        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)

        # Build command
        cmd = build_command(args)

        logger.info("Executing visualization command:")
        logger.info(" ".join(cmd))

        result = run_command(cmd, cwd=PROJECT_ROOT)

        if result.returncode == 0:
            logger.info("Attention visualization completed successfully!")
            logger.info(f"Results saved to: {args.output_dir}")

            # Analyze results
            logger.info("Analyzing attention scores...")
            analyze_attention_scores(args.output_dir, args.visualize_data_dir)

            # Generate summary
            generate_summary_report(args.output_dir, args.visualize_data_dir)

        else:
            logger.error("Visualization failed!")
            logger.error(f"Error output: {result.stderr}")
            if result.stdout:
                logger.info(f"Standard output: {result.stdout}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
