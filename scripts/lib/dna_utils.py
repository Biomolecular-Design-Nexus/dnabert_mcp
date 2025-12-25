"""
DNA sequence utilities for MCP scripts.

Functions for processing DNA sequences, k-mer conversion, and validation.
"""

import re
from typing import List, Union
import pandas as pd


def seq2kmer(seq: str, k: int) -> str:
    """
    Convert DNA sequence to k-mer tokens.

    Args:
        seq: DNA sequence (e.g., "ATCGATCG")
        k: K-mer size (3, 4, 5, or 6)

    Returns:
        Space-separated k-mer string (e.g., "ATC TCG CGA GAT ATC TCG")
    """
    if len(seq) < k:
        return ""

    kmer_list = []
    for i in range(len(seq) - k + 1):
        kmer_list.append(seq[i:i+k])
    return " ".join(kmer_list)


def kmer2seq(kmer_str: str) -> str:
    """
    Convert k-mer string back to DNA sequence (approximate).

    Args:
        kmer_str: Space-separated k-mer string

    Returns:
        Reconstructed DNA sequence
    """
    kmers = kmer_str.strip().split()
    if not kmers:
        return ""

    # Start with first k-mer
    sequence = kmers[0]

    # Add last character of each subsequent k-mer
    for kmer in kmers[1:]:
        if len(kmer) > 0:
            sequence += kmer[-1]

    return sequence


def validate_dna_sequence(seq: str, allow_ambiguous: bool = False) -> bool:
    """
    Validate DNA sequence contains only valid nucleotides.

    Args:
        seq: DNA sequence to validate
        allow_ambiguous: Allow ambiguous nucleotides (N, Y, R, etc.)

    Returns:
        True if sequence is valid
    """
    if allow_ambiguous:
        pattern = r'^[ATCGNYRSWKMBDHV]+$'
    else:
        pattern = r'^[ATCG]+$'

    return bool(re.match(pattern, seq.upper()))


def clean_dna_sequence(seq: str, remove_invalid: bool = True) -> str:
    """
    Clean DNA sequence by removing invalid characters.

    Args:
        seq: Raw DNA sequence
        remove_invalid: Remove invalid characters vs raise error

    Returns:
        Cleaned DNA sequence
    """
    # Convert to uppercase
    seq = seq.upper()

    # Remove whitespace
    seq = re.sub(r'\s', '', seq)

    # Handle invalid characters
    if remove_invalid:
        seq = re.sub(r'[^ATCG]', '', seq)
    else:
        if not validate_dna_sequence(seq):
            raise ValueError(f"Invalid characters in DNA sequence: {seq}")

    return seq


def reverse_complement(seq: str) -> str:
    """
    Get reverse complement of DNA sequence.

    Args:
        seq: DNA sequence

    Returns:
        Reverse complement sequence
    """
    complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    return ''.join(complement.get(base, 'N') for base in reversed(seq.upper()))


def gc_content(seq: str) -> float:
    """
    Calculate GC content of DNA sequence.

    Args:
        seq: DNA sequence

    Returns:
        GC content as fraction (0.0 to 1.0)
    """
    seq = seq.upper()
    gc_count = seq.count('G') + seq.count('C')
    total_bases = len([base for base in seq if base in 'ATCG'])

    if total_bases == 0:
        return 0.0

    return gc_count / total_bases


def sequence_stats(sequences: List[str]) -> dict:
    """
    Calculate statistics for a list of DNA sequences.

    Args:
        sequences: List of DNA sequences

    Returns:
        Dict with statistics
    """
    if not sequences:
        return {}

    lengths = [len(seq) for seq in sequences]
    gc_contents = [gc_content(seq) for seq in sequences]

    return {
        "num_sequences": len(sequences),
        "length": {
            "mean": sum(lengths) / len(lengths),
            "min": min(lengths),
            "max": max(lengths),
            "total": sum(lengths)
        },
        "gc_content": {
            "mean": sum(gc_contents) / len(gc_contents),
            "min": min(gc_contents),
            "max": max(gc_contents)
        }
    }


def prepare_sequences_for_dnabert(
    sequences: List[str],
    kmer: int = 6,
    max_length: int = 510,
    clean: bool = True
) -> List[str]:
    """
    Prepare DNA sequences for DNABERT processing.

    Args:
        sequences: List of DNA sequences
        kmer: K-mer size for tokenization
        max_length: Maximum sequence length (in nucleotides, not k-mers)
        clean: Whether to clean sequences

    Returns:
        List of k-mer formatted sequences
    """
    processed = []

    for seq in sequences:
        # Clean sequence if requested
        if clean:
            seq = clean_dna_sequence(seq)

        # Truncate if too long
        if len(seq) > max_length:
            seq = seq[:max_length]

        # Skip if too short for k-mer
        if len(seq) < kmer:
            processed.append("")  # Empty k-mer string
            continue

        # Convert to k-mer
        kmer_seq = seq2kmer(seq, kmer)
        processed.append(kmer_seq)

    return processed


def is_kmer_format(seq: str) -> bool:
    """
    Check if sequence is already in k-mer format (space-separated).

    Args:
        seq: Sequence string

    Returns:
        True if already k-mer format
    """
    return ' ' in seq.strip()


def get_kmer_vocab_size(k: int) -> int:
    """
    Calculate vocabulary size for k-mer tokenization.

    Args:
        k: K-mer size

    Returns:
        Number of possible k-mers (4^k)
    """
    return 4 ** k


def split_sequences(
    data: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    random_state: int = 42
) -> tuple:
    """
    Split sequence dataset into train/validation/test sets.

    Args:
        data: DataFrame with sequences
        train_ratio: Fraction for training
        val_ratio: Fraction for validation (rest goes to test)
        random_state: Random seed

    Returns:
        (train_df, val_df, test_df)
    """
    # Shuffle data
    data_shuffled = data.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    n_total = len(data_shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_df = data_shuffled[:n_train]
    val_df = data_shuffled[n_train:n_train + n_val]
    test_df = data_shuffled[n_train + n_val:]

    print(f"Split {n_total} sequences: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")

    return train_df, val_df, test_df