#!/usr/bin/env python3
"""
DNABERT Use Case 5: Genomic Variants Analysis (SNPs)

This script demonstrates how to analyze the effect of genomic variants (SNPs, indels)
on DNA sequence predictions using DNABERT.

Usage:
    python examples/use_case_5_genomic_variants.py --model_path ./ft_output --data_file examples/data/ft/6/dev.tsv --output_dir ./variants

Requirements:
    - Fine-tuned DNABERT model
    - Original sequence data
    - Mutation specification file (optional)

Environment: env_py36
"""

import argparse
import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

from usecase_utils import DNABERT_ROOT, PROJECT_ROOT, python_command, run_command

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze genomic variants using DNABERT")

    # Model configuration
    parser.add_argument("--kmer", type=int, default=6,
                        help="K-mer size (3, 4, 5, or 6). Default: 6")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to fine-tuned DNABERT model directory")

    # Data configuration
    parser.add_argument("--data_file", type=str, required=True,
                        help="Path to sequence file (e.g., dev.tsv)")
    parser.add_argument("--mut_file", type=str,
                        help="Path to mutation specification file (optional)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for variant analysis")

    # Mutation parameters
    parser.add_argument("--max_seq_length", type=int, default=75,
                        help="Maximum sequence length for prediction")
    parser.add_argument("--per_gpu_pred_batch_size", type=int, default=128,
                        help="Prediction batch size per GPU")

    # System
    parser.add_argument("--n_process", type=int, default=48,
                        help="Number of processes for prediction")

    return parser.parse_args()

def validate_inputs(args):
    """Validate input arguments and files."""

    # Check model path
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path not found: {args.model_path}")

    # Check data file
    if not os.path.exists(args.data_file):
        raise FileNotFoundError(f"Data file not found: {args.data_file}")

    # Check mutation file if provided
    if args.mut_file and not os.path.exists(args.mut_file):
        raise FileNotFoundError(f"Mutation file not found: {args.mut_file}")

    # Validate k-mer size
    if args.kmer not in [3, 4, 5, 6]:
        raise ValueError(f"Invalid k-mer size: {args.kmer}. Must be 3, 4, 5, or 6.")

    logger.info(f"Using k-mer size: {args.kmer}")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Data file: {args.data_file}")
    if args.mut_file:
        logger.info(f"Mutation file: {args.mut_file}")
    else:
        logger.info("No mutation file specified - will perform all possible substitutions")

def create_mutation_file(data_file, output_dir):
    """Create a default mutation file for all substitutions."""

    try:
        # Read sequences
        data = pd.read_csv(data_file, sep='\t')
        logger.info(f"Loaded {len(data)} sequences for mutation analysis")

        # Create mutation file for first few sequences (to avoid overwhelming analysis)
        mut_entries = []
        max_sequences = min(5, len(data))  # Limit to first 5 sequences

        nucleotides = ['A', 'T', 'C', 'G']

        for seq_idx in range(max_sequences):
            sequence = str(data.iloc[seq_idx]['sequence']).replace(" ", "")
            for pos in range(min(20, len(sequence))):  # Limit to first 20 positions
                original_base = sequence[pos]
                for new_base in nucleotides:
                    if new_base != original_base:
                        # Format: seq_index, start_pos, end_pos, new_base
                        mut_entries.append(f"{seq_idx}\t{pos}\t{pos+1}\t{new_base}")

        mut_file = os.path.join(output_dir, "default_mutations.txt")
        with open(mut_file, 'w') as f:
            f.write('\n'.join(mut_entries))

        logger.info(f"Created default mutation file with {len(mut_entries)} mutations")
        logger.info(f"Mutation file saved to: {mut_file}")

        return mut_file

    except Exception as e:
        logger.error(f"Error creating mutation file: {str(e)}")
        return None

def run_mutation_script(args, mut_file):
    """Run the DNABERT mutation script."""

    # Prepare output directory for mutations
    mut_output_dir = os.path.join(args.output_dir, "mutations")
    os.makedirs(mut_output_dir, exist_ok=True)

    # Build mutation command
    mut_cmd = python_command("repo/DNABERT/SNP/mutate_seqs.py", [
        args.data_file,
        mut_output_dir,
        "--k", str(args.kmer)
    ])

    if mut_file:
        mut_cmd.extend(["--mut_file", mut_file])

    logger.info("Running sequence mutation:")
    logger.info(" ".join(mut_cmd))

    result = run_command(mut_cmd, cwd=DNABERT_ROOT / "SNP")

    if result.returncode != 0:
        logger.error("Mutation script failed!")
        logger.error(f"Error: {result.stderr}")
        return None

    logger.info("Sequence mutation completed successfully")

    # Check for generated files
    mut_dev_file = os.path.join(mut_output_dir, "dev.tsv")
    if os.path.exists(mut_dev_file):
        logger.info(f"Mutated sequences saved to: {mut_dev_file}")
        return mut_output_dir
    else:
        logger.error("Expected mutation output file not found")
        return None

def predict_original_sequences(args):
    """Generate predictions for original sequences."""

    pred_cmd = python_command("repo/DNABERT/examples/run_finetune.py", [
        "--model_type", "dna",
        "--tokenizer_name", str(Path(args.model_path).resolve()),
        "--model_name_or_path", args.model_path,
        "--task_name", "dnaprom",
        "--do_predict",
        "--data_dir", os.path.dirname(args.data_file),
        "--max_seq_length", str(args.max_seq_length),
        "--per_gpu_pred_batch_size", str(args.per_gpu_pred_batch_size),
        "--output_dir", args.model_path,
        "--predict_dir", os.path.join(args.output_dir, "original_predictions"),
        "--n_process", str(args.n_process)
    ])

    logger.info("Generating predictions for original sequences:")
    logger.info(" ".join(pred_cmd))

    result = run_command(pred_cmd, cwd=PROJECT_ROOT)

    if result.returncode != 0:
        logger.error("Original sequence prediction failed!")
        logger.error(f"Error: {result.stderr}")
        return None

    orig_pred_file = os.path.join(args.output_dir, "original_predictions", "pred_results.npy")
    if os.path.exists(orig_pred_file):
        logger.info("Original predictions completed successfully")
        return orig_pred_file
    else:
        logger.error("Original prediction file not found")
        return None

def predict_mutated_sequences(args, mut_output_dir):
    """Generate predictions for mutated sequences."""

    pred_cmd = python_command("repo/DNABERT/examples/run_finetune.py", [
        "--model_type", "dna",
        "--tokenizer_name", str(Path(args.model_path).resolve()),
        "--model_name_or_path", args.model_path,
        "--task_name", "dnaprom",
        "--do_predict",
        "--data_dir", mut_output_dir,
        "--max_seq_length", str(args.max_seq_length),
        "--per_gpu_pred_batch_size", str(args.per_gpu_pred_batch_size),
        "--output_dir", args.model_path,
        "--predict_dir", os.path.join(args.output_dir, "mutated_predictions"),
        "--n_process", str(args.n_process)
    ])

    logger.info("Generating predictions for mutated sequences:")
    logger.info(" ".join(pred_cmd))

    result = run_command(pred_cmd, cwd=PROJECT_ROOT)

    if result.returncode != 0:
        logger.error("Mutated sequence prediction failed!")
        logger.error(f"Error: {result.stderr}")
        return None

    mut_pred_file = os.path.join(args.output_dir, "mutated_predictions", "pred_results.npy")
    if os.path.exists(mut_pred_file):
        logger.info("Mutated predictions completed successfully")
        return mut_pred_file
    else:
        logger.error("Mutated prediction file not found")
        return None

def analyze_variant_effects(args, orig_pred_file, mut_pred_file, mut_output_dir):
    """Analyze the effects of variants on predictions."""

    snp_cmd = python_command("repo/DNABERT/SNP/SNP.py", [
        "--orig_seq_file", args.data_file,
        "--orig_pred_file", orig_pred_file,
        "--mut_seq_file", os.path.join(mut_output_dir, "dev.tsv"),
        "--mut_pred_file", mut_pred_file,
        "--save_file_dir", args.output_dir
    ])

    logger.info("Analyzing variant effects:")
    logger.info(" ".join(snp_cmd))

    os.makedirs(args.output_dir, exist_ok=True)
    result = run_command(snp_cmd, cwd=DNABERT_ROOT / "SNP")

    if result.returncode != 0:
        logger.error("SNP analysis failed!")
        logger.error(f"Error: {result.stderr}")
        return None

    # Check for results
    results_file = os.path.join(args.output_dir, "mutations.tsv")
    if os.path.exists(results_file):
        logger.info(f"Variant analysis completed successfully")
        logger.info(f"Results saved to: {results_file}")

        # Load and analyze results
        try:
            results = pd.read_csv(results_file, sep='\t')
            logger.info(f"Analyzed {len(results)} mutations")

            # Basic statistics
            if 'difference_score' in results.columns:
                diff_scores = results['difference_score']
                logger.info(f"Difference score statistics:")
                logger.info(f"  Mean: {diff_scores.mean():.4f}")
                logger.info(f"  Std: {diff_scores.std():.4f}")
                logger.info(f"  Min: {diff_scores.min():.4f}")
                logger.info(f"  Max: {diff_scores.max():.4f}")

                # Count significant effects (absolute difference > threshold)
                threshold = 0.1
                significant = (np.abs(diff_scores) > threshold).sum()
                logger.info(f"Mutations with |effect| > {threshold}: {significant}")

            return results_file

        except Exception as e:
            logger.warning(f"Could not analyze results file: {str(e)}")
            return results_file

    else:
        logger.error("SNP analysis results file not found")
        return None

def main():
    args = parse_args()

    logger.info("Starting DNABERT genomic variants analysis...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Validate inputs
        validate_inputs(args)

        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)

        # Create mutation file if not provided
        mut_file = args.mut_file
        if not mut_file:
            logger.info("Creating default mutation file...")
            mut_file = create_mutation_file(args.data_file, args.output_dir)
            if not mut_file:
                logger.error("Failed to create mutation file")
                sys.exit(1)

        # Step 1: Generate mutated sequences
        logger.info("Step 1: Generating mutated sequences...")
        mut_output_dir = run_mutation_script(args, mut_file)
        if not mut_output_dir:
            sys.exit(1)

        # Step 2: Predict original sequences
        logger.info("Step 2: Predicting original sequences...")
        orig_pred_file = predict_original_sequences(args)
        if not orig_pred_file:
            sys.exit(1)

        # Step 3: Predict mutated sequences
        logger.info("Step 3: Predicting mutated sequences...")
        mut_pred_file = predict_mutated_sequences(args, mut_output_dir)
        if not mut_pred_file:
            sys.exit(1)

        # Step 4: Analyze variant effects
        logger.info("Step 4: Analyzing variant effects...")
        results_file = analyze_variant_effects(args, orig_pred_file, mut_pred_file, mut_output_dir)
        if not results_file:
            sys.exit(1)

        logger.info("Genomic variants analysis completed successfully!")
        logger.info(f"Final results saved to: {results_file}")

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
