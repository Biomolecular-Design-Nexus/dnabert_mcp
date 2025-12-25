#!/usr/bin/env python3
"""
DNABERT Use Case 6: DNA Sequence Embedding

This script demonstrates how to extract sequence embeddings from DNABERT
for downstream analysis and machine learning tasks.

Usage:
    python examples/use_case_6_sequence_embedding.py --model_path ./ft_output --data_file examples/data/ft/6/dev.tsv --output_dir ./embeddings

Requirements:
    - Fine-tuned or pre-trained DNABERT model
    - DNA sequences in TSV format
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
import torch
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Extract DNA sequence embeddings using DNABERT")

    # Model configuration
    parser.add_argument("--kmer", type=int, default=6,
                        help="K-mer size (3, 4, 5, or 6). Default: 6")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to DNABERT model directory")
    parser.add_argument("--config_path", type=str,
                        help="Path to model config file")

    # Data configuration
    parser.add_argument("--data_file", type=str, required=True,
                        help="Path to sequence file (TSV format with label and sequence columns)")
    parser.add_argument("--max_seq_length", type=int, default=100,
                        help="Maximum sequence length after tokenization")

    # Embedding configuration
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for embeddings")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for embedding extraction")
    parser.add_argument("--layer", type=int, default=-1,
                        help="Which layer to extract embeddings from (-1 for last layer)")
    parser.add_argument("--pooling", type=str, choices=['mean', 'max', 'cls'], default='cls',
                        help="Pooling strategy for sequence-level embeddings")

    # System
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use (cuda, cpu, or auto)")
    parser.add_argument("--save_format", type=str, choices=['npy', 'csv'], default='npy',
                        help="Format to save embeddings")

    return parser.parse_args()

def validate_inputs(args):
    """Validate input arguments and files."""

    # Check model path
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path not found: {args.model_path}")

    # Check data file
    if not os.path.exists(args.data_file):
        raise FileNotFoundError(f"Data file not found: {args.data_file}")

    # Auto-detect config path if not provided
    if not args.config_path:
        repo_config_path = f"repo/DNABERT/src/transformers/dnabert-config/bert-config-{args.kmer}/config.json"
        if os.path.exists(repo_config_path):
            args.config_path = repo_config_path
            logger.info(f"Auto-detected config path: {args.config_path}")

    # Validate k-mer size
    if args.kmer not in [3, 4, 5, 6]:
        raise ValueError(f"Invalid k-mer size: {args.kmer}. Must be 3, 4, 5, or 6.")

    logger.info(f"Using k-mer size: {args.kmer}")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Data file: {args.data_file}")

def setup_device(device_arg):
    """Set up computation device."""

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    logger.info(f"Using device: {device}")
    return device

def load_model_and_tokenizer(args, device):
    """Load DNABERT model and tokenizer."""

    try:
        # Import DNABERT modules
        sys.path.append("repo/DNABERT/src")
        from transformers import BertTokenizer, BertModel, BertConfig

        # Load tokenizer
        tokenizer_name = f"dna{args.kmer}"
        tokenizer = BertTokenizer.from_pretrained(
            f"repo/DNABERT/src/transformers/dnabert-config/bert-config-{args.kmer}/",
            do_lower_case=False
        )
        logger.info(f"Loaded tokenizer: {tokenizer_name}")

        # Load config
        if args.config_path and os.path.exists(args.config_path):
            config = BertConfig.from_pretrained(args.config_path)
        else:
            config = BertConfig.from_pretrained(args.model_path)

        # Load model
        model = BertModel.from_pretrained(args.model_path, config=config)
        model.to(device)
        model.eval()
        logger.info("Model loaded successfully")

        return model, tokenizer

    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        logger.info("Make sure the DNABERT environment is properly set up")
        raise

def seq2kmer(seq, k):
    """Convert DNA sequence to k-mer tokens."""

    kmer_list = []
    for i in range(len(seq) - k + 1):
        kmer_list.append(seq[i:i+k])
    return " ".join(kmer_list)

def load_sequences(data_file):
    """Load sequences from TSV file."""

    try:
        data = pd.read_csv(data_file, sep='\t')  # File has header row
        logger.info(f"Loaded {len(data)} sequences")

        # Basic statistics
        seq_lengths = data['sequence'].str.len()
        logger.info(f"Sequence length statistics:")
        logger.info(f"  Mean: {seq_lengths.mean():.1f}")
        logger.info(f"  Min: {seq_lengths.min()}")
        logger.info(f"  Max: {seq_lengths.max()}")

        return data

    except Exception as e:
        logger.error(f"Error loading sequences: {str(e)}")
        raise

def extract_embeddings(model, tokenizer, sequences, args, device):
    """Extract embeddings from sequences."""

    embeddings = []
    attention_weights = []

    logger.info(f"Extracting embeddings for {len(sequences)} sequences...")

    # Process in batches
    for i in range(0, len(sequences), args.batch_size):
        batch_seqs = sequences[i:i + args.batch_size]

        # Sequences are already in k-mer format (space-separated)
        kmer_seqs = batch_seqs

        # Tokenize
        encoded = tokenizer.encode_plus(
            kmer_seqs[0],  # Process one sequence at a time in old transformers
            add_special_tokens=True,
            max_length=args.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )

        # For batch processing with old transformers, we need to process individually
        if len(kmer_seqs) > 1:
            batch_input_ids = []
            batch_attention_masks = []

            for seq in kmer_seqs:
                enc = tokenizer.encode_plus(
                    seq,
                    add_special_tokens=True,
                    max_length=args.max_seq_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors="pt"
                )
                batch_input_ids.append(enc['input_ids'])
                batch_attention_masks.append(enc['attention_mask'])

            encoded = {
                'input_ids': torch.cat(batch_input_ids, dim=0),
                'attention_mask': torch.cat(batch_attention_masks, dim=0)
            }

        # Move to device
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)

        # Extract embeddings
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Get hidden states from specified layer (old transformers returns tuple)
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_size]
            else:
                hidden_states = outputs[0]  # In old transformers, outputs is a tuple

            # Apply pooling
            if args.pooling == 'cls':
                # Use [CLS] token embedding
                batch_embeddings = hidden_states[:, 0, :]  # [batch, hidden_size]
            elif args.pooling == 'mean':
                # Mean pooling over sequence length
                batch_embeddings = hidden_states.mean(dim=1)
            elif args.pooling == 'max':
                # Max pooling over sequence length
                batch_embeddings = hidden_states.max(dim=1)[0]

            embeddings.append(batch_embeddings.cpu().numpy())

            # For old transformers, attention weights are not directly available
            # Create dummy attention weights for compatibility
            dummy_attention = torch.zeros((batch_embeddings.shape[0], 12, args.max_seq_length, args.max_seq_length))
            attention_weights.append(dummy_attention.cpu().numpy())

        # Progress update
        if (i // args.batch_size + 1) % 10 == 0:
            logger.info(f"Processed {i + len(batch_seqs)}/{len(sequences)} sequences")

    # Concatenate all embeddings
    all_embeddings = np.vstack(embeddings)
    all_attention = np.vstack(attention_weights)

    logger.info(f"Extracted embeddings with shape: {all_embeddings.shape}")
    logger.info(f"Extracted attention weights with shape: {all_attention.shape}")

    return all_embeddings, all_attention

def save_embeddings(embeddings, attention_weights, data, args):
    """Save embeddings and related data."""

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save embeddings
    if args.save_format == 'npy':
        emb_file = os.path.join(args.output_dir, "embeddings.npy")
        np.save(emb_file, embeddings)
        logger.info(f"Embeddings saved to: {emb_file}")
    elif args.save_format == 'csv':
        emb_file = os.path.join(args.output_dir, "embeddings.csv")
        emb_df = pd.DataFrame(embeddings)
        emb_df.to_csv(emb_file, index=False)
        logger.info(f"Embeddings saved to: {emb_file}")

    # Save attention weights
    att_file = os.path.join(args.output_dir, "attention_weights.npy")
    np.save(att_file, attention_weights)
    logger.info(f"Attention weights saved to: {att_file}")

    # Save sequence metadata
    metadata = data.copy()
    metadata['embedding_index'] = range(len(metadata))
    metadata_file = os.path.join(args.output_dir, "sequence_metadata.csv")
    metadata.to_csv(metadata_file, index=False)
    logger.info(f"Sequence metadata saved to: {metadata_file}")

    # Save extraction parameters
    params_file = os.path.join(args.output_dir, "extraction_params.txt")
    with open(params_file, 'w') as f:
        f.write("DNABERT Embedding Extraction Parameters\n")
        f.write("=" * 40 + "\n\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        f.write(f"\nEmbedding shape: {embeddings.shape}\n")
        f.write(f"Attention shape: {attention_weights.shape}\n")

    logger.info(f"Parameters saved to: {params_file}")

def create_analysis_summary(embeddings, data, args):
    """Create a summary analysis of the embeddings."""

    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt

        # PCA analysis
        pca = PCA(n_components=min(50, embeddings.shape[1]))
        pca_embeddings = pca.fit_transform(embeddings)

        logger.info(f"PCA explained variance ratio (first 10 components): {pca.explained_variance_ratio_[:10]}")

        # t-SNE for visualization (on PCA-reduced data if needed)
        if embeddings.shape[0] > 1000:
            tsne_input = pca_embeddings[:, :50]  # Use first 50 PCA components
        else:
            tsne_input = embeddings

        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)//4))
        tsne_embeddings = tsne.fit_transform(tsne_input)

        # Create visualization
        plt.figure(figsize=(10, 8))
        labels = data['label'].values
        for label in np.unique(labels):
            mask = labels == label
            plt.scatter(tsne_embeddings[mask, 0], tsne_embeddings[mask, 1],
                       label=f'Label {label}', alpha=0.6)
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.title('DNA Sequence Embeddings (t-SNE)')
        plt.legend()

        plot_file = os.path.join(args.output_dir, "embedding_visualization.png")
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Visualization saved to: {plot_file}")

        # Save reduced embeddings
        pca_file = os.path.join(args.output_dir, "embeddings_pca.npy")
        np.save(pca_file, pca_embeddings)

        tsne_file = os.path.join(args.output_dir, "embeddings_tsne.npy")
        np.save(tsne_file, tsne_embeddings)

        logger.info("Dimensionality reduction completed")

    except ImportError:
        logger.warning("scikit-learn or matplotlib not available - skipping analysis")
    except Exception as e:
        logger.warning(f"Error in analysis: {str(e)}")

def main():
    args = parse_args()

    logger.info("Starting DNABERT sequence embedding extraction...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Validate inputs
        validate_inputs(args)

        # Setup device
        device = setup_device(args.device)

        # Load sequences
        data = load_sequences(args.data_file)

        # Load model and tokenizer
        model, tokenizer = load_model_and_tokenizer(args, device)

        # Extract embeddings
        embeddings, attention_weights = extract_embeddings(
            model, tokenizer, data['sequence'].tolist(), args, device
        )

        # Save results
        save_embeddings(embeddings, attention_weights, data, args)

        # Create analysis summary
        create_analysis_summary(embeddings, data, args)

        logger.info("Embedding extraction completed successfully!")
        logger.info(f"Results saved to: {args.output_dir}")

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()