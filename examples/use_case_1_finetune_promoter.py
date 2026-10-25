#!/usr/bin/env python3
"""
DNABERT Use Case 1: Fine-tune for Promoter Prediction

This script demonstrates how to fine-tune a pre-trained DNABERT model for
DNA promoter prediction tasks.

Usage:
    python examples/use_case_1_finetune_promoter.py --model_path /path/to/pretrained --output_dir ./ft_output

Requirements:
    - Pre-trained DNABERT model (DNABERT-6 recommended)
    - Training/validation data in TSV format
    - PyTorch >= 1.7
    - Transformers library (DNABERT version)

Environment: env_py36
"""

import argparse
import math
import os
import sys
import logging
from pathlib import Path

from usecase_utils import DNABERT_ROOT, PROJECT_ROOT, python_command, run_command

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune DNABERT for promoter prediction")

    # Model configuration
    parser.add_argument("--kmer", type=int, default=6,
                        help="K-mer size (3, 4, 5, or 6). Default: 6")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to pre-trained DNABERT model directory")
    parser.add_argument("--config_path", type=str,
                        help="Path to model config file (auto-detected if not provided)")

    # Data configuration
    parser.add_argument("--data_dir", type=str, default="examples/data/ft/6",
                        help="Directory containing train.tsv and dev.tsv files")
    parser.add_argument("--max_seq_length", type=int, default=100,
                        help="Maximum sequence length after tokenization")

    # Training configuration
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for fine-tuned model")
    parser.add_argument("--num_train_epochs", type=float, default=5.0,
                        help="Whole number of training epochs (minimum 1)")
    parser.add_argument("--per_gpu_train_batch_size", type=int, default=32,
                        help="Training batch size per GPU")
    parser.add_argument("--per_gpu_eval_batch_size", type=int, default=32,
                        help="Evaluation batch size per GPU")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--warmup_percent", type=float, default=0.1,
                        help="Warmup percentage")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.1,
                        help="Hidden dropout probability")

    # Monitoring
    parser.add_argument("--evaluate_during_training", action="store_true",
                        help="Run evaluation during training")
    parser.add_argument("--logging_steps", type=int, default=100,
                        help="Log every X updates steps")
    parser.add_argument("--save_steps", type=int, default=4000,
                        help="Save checkpoint every X updates steps")

    # System
    parser.add_argument("--n_process", type=int, default=8,
                        help="Number of processes for data loading")
    parser.add_argument("--overwrite_output", action="store_true",
                        help="Overwrite output directory")
    parser.add_argument("--fp16", action="store_true",
                        help="Use mixed precision training (requires apex)")

    return parser.parse_args()

def validate_num_train_epochs(value):
    """Reject epoch counts the pinned DNABERT training loop cannot honor."""
    epochs = float(value)
    if not math.isfinite(epochs) or epochs < 1 or not epochs.is_integer():
        raise ValueError(
            "--num_train_epochs must be a whole number >= 1 for pinned DNABERT"
        )


def validate_inputs(args):
    """Validate input arguments and files."""

    validate_num_train_epochs(args.num_train_epochs)

    # Check model path
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path not found: {args.model_path}")

    # Check data directory
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    train_file = os.path.join(args.data_dir, "train.tsv")
    dev_file = os.path.join(args.data_dir, "dev.tsv")

    if not os.path.exists(train_file):
        raise FileNotFoundError(f"Training file not found: {train_file}")
    if not os.path.exists(dev_file):
        raise FileNotFoundError(f"Development file not found: {dev_file}")

    # Auto-detect config path if not provided
    if not args.config_path:
        # Look for config in the repo
        repo_config_path = str(
            DNABERT_ROOT
            / "src/transformers/dnabert-config/bert-config-{}".format(args.kmer)
            / "config.json"
        )
        if os.path.exists(repo_config_path):
            args.config_path = repo_config_path
            logger.info(f"Auto-detected config path: {args.config_path}")
        else:
            logger.warning("Config path not found. Using default from model directory.")

    # Validate k-mer size
    if args.kmer not in [3, 4, 5, 6]:
        raise ValueError(f"Invalid k-mer size: {args.kmer}. Must be 3, 4, 5, or 6.")

    logger.info(f"Using k-mer size: {args.kmer}")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Data directory: {args.data_dir}")

def build_command(args):
    """Build the DNABERT fine-tuning command."""

    cmd_parts = [
        "--model_type", "dna",
        "--tokenizer_name", str(Path(args.model_path).resolve()),
        "--model_name_or_path", args.model_path,
        "--task_name", "dnaprom",
        "--do_train",
        "--do_eval",
        "--data_dir", args.data_dir,
        "--max_seq_length", str(args.max_seq_length),
        "--per_gpu_eval_batch_size", str(args.per_gpu_eval_batch_size),
        "--per_gpu_train_batch_size", str(args.per_gpu_train_batch_size),
        "--learning_rate", str(args.learning_rate),
        "--num_train_epochs", str(args.num_train_epochs),
        "--output_dir", args.output_dir,
        "--logging_steps", str(args.logging_steps),
        "--save_steps", str(args.save_steps),
        "--warmup_percent", str(args.warmup_percent),
        "--hidden_dropout_prob", str(args.hidden_dropout_prob),
        "--weight_decay", str(args.weight_decay),
        "--n_process", str(args.n_process)
    ]

    if args.config_path:
        cmd_parts.extend(["--config_name", args.config_path])

    if args.evaluate_during_training:
        cmd_parts.append("--evaluate_during_training")

    if args.overwrite_output:
        cmd_parts.append("--overwrite_output")

    if args.fp16:
        cmd_parts.append("--fp16")

    return python_command("repo/DNABERT/examples/run_finetune.py", cmd_parts)

def main():
    args = parse_args()

    logger.info("Starting DNABERT fine-tuning for promoter prediction...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Validate inputs
        validate_inputs(args)

        # Create output directory
        os.makedirs(args.output_dir, exist_ok=args.overwrite_output)

        # Build command
        cmd = build_command(args)

        logger.info("Executing fine-tuning command:")
        logger.info(" ".join(cmd))

        result = run_command(cmd, cwd=PROJECT_ROOT)

        if result.returncode == 0:
            logger.info("Fine-tuning completed successfully!")
            logger.info(f"Model saved to: {args.output_dir}")
        else:
            logger.error("Fine-tuning failed!")
            logger.error(f"Error output: {result.stderr}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
