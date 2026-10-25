#!/usr/bin/env python3
"""
DNABERT Use Case 2: DNA Sequence Prediction/Classification

This script demonstrates how to use a fine-tuned DNABERT model for
DNA sequence prediction and classification.

Usage:
    python examples/use_case_2_predict_sequences.py --model_path ./ft_output --data_dir examples/data/ft/6 --output_dir ./predictions

Requirements:
    - Fine-tuned DNABERT model
    - Test data in TSV format (dev.tsv)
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
    parser = argparse.ArgumentParser(description="Predict DNA sequences using fine-tuned DNABERT")

    # Model configuration
    parser.add_argument("--kmer", type=int, default=6,
                        help="K-mer size (3, 4, 5, or 6). Default: 6")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to fine-tuned DNABERT model directory")

    # Data configuration
    parser.add_argument("--data_dir", type=str, default="examples/data/ft/6",
                        help="Directory containing dev.tsv file for prediction")
    parser.add_argument("--max_seq_length", type=int, default=75,
                        help="Maximum sequence length after tokenization")

    # Prediction configuration
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for predictions")
    parser.add_argument("--per_gpu_pred_batch_size", type=int, default=128,
                        help="Prediction batch size per GPU")

    # System
    parser.add_argument("--n_process", type=int, default=48,
                        help="Number of processes for data loading")
    parser.add_argument("--fp16", action="store_true",
                        help="Use mixed precision (requires apex)")

    return parser.parse_args()

def validate_inputs(args):
    """Validate input arguments and files."""

    # Check model path
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path not found: {args.model_path}")

    # Check data directory
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    dev_file = os.path.join(args.data_dir, "dev.tsv")
    if not os.path.exists(dev_file):
        raise FileNotFoundError(f"Development file not found: {dev_file}")

    # Validate k-mer size
    if args.kmer not in [3, 4, 5, 6]:
        raise ValueError(f"Invalid k-mer size: {args.kmer}. Must be 3, 4, 5, or 6.")

    logger.info(f"Using k-mer size: {args.kmer}")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Data directory: {args.data_dir}")

def build_command(args):
    """Build the DNABERT prediction command."""

    cmd_parts = [
        "--model_type", "dna",
        "--tokenizer_name", str(Path(args.model_path).resolve()),
        "--model_name_or_path", args.model_path,
        "--task_name", "dnaprom",
        "--do_predict",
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

def analyze_predictions(output_dir, data_dir):
    """Analyze prediction results."""

    pred_file = os.path.join(output_dir, "pred_results.npy")
    if not os.path.exists(pred_file):
        logger.warning(f"Prediction file not found: {pred_file}")
        return

    try:
        # Load predictions
        predictions = np.load(pred_file)
        logger.info(f"Loaded predictions with shape: {predictions.shape}")

        # Load original data for comparison
        dev_file = os.path.join(data_dir, "dev.tsv")
        if os.path.exists(dev_file):
            data = pd.read_csv(dev_file, sep='\t')
            logger.info(f"Loaded {len(data)} test sequences")

            probabilities = np.asarray(predictions)
            if probabilities.ndim == 2:
                probabilities = probabilities[:, 1]
            elif probabilities.ndim != 1:
                raise ValueError(
                    "Expected pred_results.npy to be [N] or [N,2], got {}".format(
                        probabilities.shape
                    )
                )
            binary_preds = (probabilities > 0.5).astype(int)

            # Create results dataframe
            results = pd.DataFrame({
                'sequence': data['sequence'].values[:len(probabilities)],
                'true_label': data['label'].values[:len(probabilities)],
                'predicted_label': binary_preds,
                'prediction_probability': probabilities
            })

            # Save detailed results
            results_file = os.path.join(output_dir, "detailed_predictions.csv")
            results.to_csv(results_file, index=False)
            logger.info(f"Detailed results saved to: {results_file}")

            # Calculate accuracy
            if len(data) >= len(probabilities):
                accuracy = (results['true_label'] == results['predicted_label']).mean()
                logger.info(f"Prediction accuracy: {accuracy:.4f}")

                # Summary statistics
                logger.info(f"True positives: {((results['true_label'] == 1) & (results['predicted_label'] == 1)).sum()}")
                logger.info(f"True negatives: {((results['true_label'] == 0) & (results['predicted_label'] == 0)).sum()}")
                logger.info(f"False positives: {((results['true_label'] == 0) & (results['predicted_label'] == 1)).sum()}")
                logger.info(f"False negatives: {((results['true_label'] == 1) & (results['predicted_label'] == 0)).sum()}")

            return results

    except Exception as e:
        logger.error(f"Error analyzing predictions: {str(e)}")
        return None

def main():
    args = parse_args()

    logger.info("Starting DNABERT sequence prediction...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Validate inputs
        validate_inputs(args)

        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)

        # Build command
        cmd = build_command(args)

        logger.info("Executing prediction command:")
        logger.info(" ".join(cmd))

        result = run_command(cmd, cwd=PROJECT_ROOT)

        if result.returncode == 0:
            logger.info("Prediction completed successfully!")
            logger.info(f"Results saved to: {args.output_dir}")

            # Analyze results
            logger.info("Analyzing prediction results...")
            analyze_predictions(args.output_dir, args.data_dir)

        else:
            logger.error("Prediction failed!")
            logger.error(f"Error output: {result.stderr}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
