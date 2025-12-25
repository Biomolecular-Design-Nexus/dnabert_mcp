#!/usr/bin/env python3
"""
DNABERT Use Case 4: Motif Analysis

This script demonstrates how to perform motif analysis using DNABERT attention scores
to discover important DNA sequence patterns.

Usage:
    python examples/use_case_4_motif_analysis.py --data_dir examples/data/ft/6 --predict_dir ./visualizations --output_dir ./motifs

Requirements:
    - Attention scores from DNABERT visualization
    - Original sequence data
    - Bio libraries for motif analysis

Environment: env_py36
"""

import argparse
import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Perform motif analysis using DNABERT attention")

    # Data configuration
    parser.add_argument("--kmer", type=int, default=6,
                        help="K-mer size used in the model. Default: 6")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing original sequence data (dev.tsv)")
    parser.add_argument("--predict_dir", type=str, required=True,
                        help="Directory containing attention scores from visualization")

    # Motif analysis parameters
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for motif analysis results")
    parser.add_argument("--window_size", type=int, default=24,
                        help="Window size for motif scanning")
    parser.add_argument("--min_len", type=int, default=5,
                        help="Minimum motif length")
    parser.add_argument("--pval_cutoff", type=float, default=0.005,
                        help="P-value cutoff for motif significance")
    parser.add_argument("--min_n_motif", type=int, default=3,
                        help="Minimum number of motif instances")
    parser.add_argument("--align_all_ties", action="store_true",
                        help="Align all tied motifs")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")

    return parser.parse_args()

def validate_inputs(args):
    """Validate input arguments and files."""

    # Check data directory
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    # Check prediction directory
    if not os.path.exists(args.predict_dir):
        raise FileNotFoundError(f"Prediction directory not found: {args.predict_dir}")

    # Check required files
    dev_file = os.path.join(args.data_dir, "dev.tsv")
    if not os.path.exists(dev_file):
        raise FileNotFoundError(f"Development file not found: {dev_file}")

    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Prediction directory: {args.predict_dir}")
    logger.info(f"Output directory: {args.output_dir}")

def build_command(args):
    """Build the motif analysis command."""

    cmd_parts = [
        "python", "repo/DNABERT/motif/find_motifs.py",
        "--data_dir", args.data_dir,
        "--predict_dir", args.predict_dir,
        "--window_size", str(args.window_size),
        "--min_len", str(args.min_len),
        "--pval_cutoff", str(args.pval_cutoff),
        "--min_n_motif", str(args.min_n_motif),
        "--save_file_dir", args.output_dir
    ]

    if args.align_all_ties:
        cmd_parts.append("--align_all_ties")

    if args.verbose:
        cmd_parts.append("--verbose")

    return cmd_parts

def analyze_motif_results(output_dir):
    """Analyze generated motif results."""

    # Look for motif files
    motif_files = []
    logo_files = []

    for root, dirs, files in os.walk(output_dir):
        for file in files:
            full_path = os.path.join(root, file)
            if file.endswith('.txt') and 'motif' in file.lower():
                motif_files.append(full_path)
            elif file.endswith('.png') and any(x in file.lower() for x in ['logo', 'weblogo']):
                logo_files.append(full_path)

    logger.info(f"Found {len(motif_files)} motif text files:")
    for file in motif_files:
        logger.info(f"  - {file}")

    logger.info(f"Found {len(logo_files)} logo image files:")
    for file in logo_files:
        logger.info(f"  - {file}")

    # Analyze motif text files
    motif_summaries = []
    for motif_file in motif_files:
        try:
            with open(motif_file, 'r') as f:
                content = f.read()

            # Extract basic information
            lines = content.strip().split('\n')
            if lines:
                motif_name = os.path.basename(motif_file).replace('.txt', '')
                motif_length = len(lines[0]) if lines else 0

                motif_summaries.append({
                    'motif_name': motif_name,
                    'file_path': motif_file,
                    'motif_length': motif_length,
                    'num_instances': len(lines)
                })

                logger.info(f"Motif {motif_name}: length={motif_length}, instances={len(lines)}")
                if lines and len(lines[0]) > 0:
                    logger.info(f"  Example sequence: {lines[0]}")

        except Exception as e:
            logger.warning(f"Could not analyze motif file {motif_file}: {str(e)}")

    return motif_summaries, logo_files

def create_motif_summary_report(output_dir, motif_summaries, logo_files):
    """Create a comprehensive motif analysis summary."""

    try:
        summary_file = os.path.join(output_dir, "motif_analysis_summary.txt")

        with open(summary_file, 'w') as f:
            f.write("DNABERT Motif Analysis Summary\n")
            f.write("=" * 40 + "\n\n")

            f.write(f"Total motifs discovered: {len(motif_summaries)}\n")
            f.write(f"Total logo images generated: {len(logo_files)}\n\n")

            if motif_summaries:
                f.write("Motif Details:\n")
                f.write("-" * 20 + "\n")

                for i, motif in enumerate(motif_summaries, 1):
                    f.write(f"{i}. {motif['motif_name']}\n")
                    f.write(f"   Length: {motif['motif_length']} bp\n")
                    f.write(f"   Instances: {motif['num_instances']}\n")
                    f.write(f"   File: {motif['file_path']}\n\n")

                # Statistics
                lengths = [m['motif_length'] for m in motif_summaries]
                instances = [m['num_instances'] for m in motif_summaries]

                f.write("Statistics:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Average motif length: {np.mean(lengths):.1f} bp\n")
                f.write(f"Range of motif lengths: {min(lengths)} - {max(lengths)} bp\n")
                f.write(f"Average instances per motif: {np.mean(instances):.1f}\n")
                f.write(f"Range of instances: {min(instances)} - {max(instances)}\n\n")

            if logo_files:
                f.write("Generated Logo Files:\n")
                f.write("-" * 20 + "\n")
                for logo in logo_files:
                    f.write(f"  - {logo}\n")

        logger.info(f"Motif analysis summary saved to: {summary_file}")

    except Exception as e:
        logger.error(f"Error creating summary report: {str(e)}")

def main():
    args = parse_args()

    logger.info("Starting DNABERT motif analysis...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Validate inputs
        validate_inputs(args)

        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)

        # Build command
        cmd = build_command(args)

        logger.info("Executing motif analysis command:")
        logger.info(" ".join(cmd))

        # Run motif analysis
        import subprocess

        result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")

        if result.returncode == 0:
            logger.info("Motif analysis completed successfully!")
            logger.info(f"Results saved to: {args.output_dir}")

            # Analyze results
            logger.info("Analyzing motif results...")
            motif_summaries, logo_files = analyze_motif_results(args.output_dir)

            # Create summary report
            create_motif_summary_report(args.output_dir, motif_summaries, logo_files)

            logger.info(f"Discovered {len(motif_summaries)} motifs")
            logger.info(f"Generated {len(logo_files)} sequence logos")

        else:
            logger.error("Motif analysis failed!")
            logger.error(f"Error output: {result.stderr}")
            if result.stdout:
                logger.info(f"Standard output: {result.stdout}")

            # Check if the motif analysis script exists
            script_path = "repo/DNABERT/motif/find_motifs.py"
            if not os.path.exists(script_path):
                logger.error(f"Motif analysis script not found: {script_path}")
                logger.info("Please ensure the DNABERT repository is properly set up.")

            sys.exit(1)

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()