"""
Shared I/O functions for MCP scripts.

These are extracted and simplified from the repo code to minimize dependencies.
"""

import json
from pathlib import Path
from typing import Union, Dict, Any
import pandas as pd
import numpy as np


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON file."""
    with open(file_path) as f:
        return json.load(f)


def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """Save data to JSON file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def load_tsv_sequences(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load DNA sequences from TSV file.

    Expected format:
    - sequence column: DNA sequences (A/T/C/G or k-mer format)
    - label column: Optional labels (defaults to 0)

    Args:
        file_path: Path to TSV file

    Returns:
        DataFrame with sequence and label columns
    """
    file_path = Path(file_path)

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
        raise RuntimeError(f"Error loading TSV file {file_path}: {e}")


def load_fasta(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load DNA sequences from FASTA file.

    Args:
        file_path: Path to FASTA file

    Returns:
        DataFrame with columns: id, sequence, label (default 0)
    """
    file_path = Path(file_path)

    sequences = []
    sequence_ids = []
    current_seq = ""
    current_id = ""

    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    # Save previous sequence
                    if current_seq and current_id:
                        sequences.append(current_seq)
                        sequence_ids.append(current_id)
                    # Start new sequence
                    current_id = line[1:]  # Remove '>'
                    current_seq = ""
                else:
                    current_seq += line

        # Save last sequence
        if current_seq and current_id:
            sequences.append(current_seq)
            sequence_ids.append(current_id)

        data = pd.DataFrame({
            'id': sequence_ids,
            'sequence': sequences,
            'label': 0  # Default label
        })

        print(f"Loaded {len(data)} sequences from FASTA file {file_path.name}")
        return data

    except Exception as e:
        raise RuntimeError(f"Error loading FASTA file {file_path}: {e}")


def save_embeddings(embeddings: np.ndarray, metadata: pd.DataFrame,
                   output_dir: Union[str, Path],
                   save_format: str = "npy",
                   attention_weights: np.ndarray = None,
                   config: Dict[str, Any] = None,
                   provenance: Dict[str, Any] = None) -> Dict[str, str]:
    """
    Save embeddings and related data.

    Args:
        embeddings: Numpy array of embeddings [N, embedding_dim]
        metadata: DataFrame with sequence information
        output_dir: Directory to save files
        save_format: Format for embeddings ("npy" or "csv")
        attention_weights: Optional attention weights array
        config: Optional configuration dict to save

    Returns:
        Dict mapping output type to file path
    """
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
    if save_format == "npy":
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

    # Save configuration parameters
    if config:
        params_file = output_dir / "extraction_params.json"
        params = {
            "config": config,
            "embedding_shape": list(embeddings.shape),
            "attention_shape": list(attention_weights.shape) if attention_weights is not None else None,
            "num_sequences": len(metadata),
            "provenance": provenance,
        }
        save_json(params, params_file)
        saved_files["params"] = str(params_file)

    return saved_files


def load_embeddings(embeddings_dir: Union[str, Path]) -> Dict[str, Any]:
    """
    Load previously saved embeddings and metadata.

    Args:
        embeddings_dir: Directory containing saved embeddings

    Returns:
        Dict containing embeddings, metadata, and parameters
    """
    embeddings_dir = Path(embeddings_dir)

    if not embeddings_dir.exists():
        raise FileNotFoundError(f"Embeddings directory not found: {embeddings_dir}")

    result = {}

    # Load embeddings
    emb_npy = embeddings_dir / "embeddings.npy"
    emb_csv = embeddings_dir / "embeddings.csv"

    if emb_npy.exists():
        result["embeddings"] = np.load(emb_npy)
    elif emb_csv.exists():
        result["embeddings"] = pd.read_csv(emb_csv).values
    else:
        raise FileNotFoundError("No embeddings file found (embeddings.npy or embeddings.csv)")

    # Load metadata
    metadata_file = embeddings_dir / "sequence_metadata.csv"
    if metadata_file.exists():
        result["metadata"] = pd.read_csv(metadata_file)

    # Load attention weights
    attention_file = embeddings_dir / "attention_weights.npy"
    if attention_file.exists():
        result["attention_weights"] = np.load(attention_file)

    # Load parameters
    params_file = embeddings_dir / "extraction_params.json"
    if params_file.exists():
        result["params"] = load_json(params_file)

    print(f"Loaded embeddings from {embeddings_dir}: {result['embeddings'].shape}")

    return result
