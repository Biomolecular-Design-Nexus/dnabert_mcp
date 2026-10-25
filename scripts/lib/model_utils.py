"""
Model utilities for DNABERT and other ML models.

Functions for loading models, setting up devices, and managing configurations.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import torch


def get_device(device_arg: str = "auto") -> torch.device:
    """
    Setup computation device.

    Args:
        device_arg: Device specification ("auto", "cuda", "cpu")

    Returns:
        PyTorch device
    """
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    print(f"Using device: {device}")
    return device


def get_model_info() -> Dict[str, Any]:
    """
    Get information about available models and compute resources.

    Returns:
        Dict with system information
    """
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": torch.get_num_threads()
    }

    if torch.cuda.is_available():
        info["cuda_devices"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_memory"] = torch.cuda.get_device_properties(0).total_memory // (1024**3)  # GB

    return info


def estimate_memory_usage(
    num_sequences: int,
    max_seq_length: int,
    embedding_dim: int = 768,
    batch_size: int = 32,
    include_attention: bool = False
) -> Dict[str, float]:
    """
    Estimate memory usage for embedding extraction.

    Args:
        num_sequences: Total number of sequences
        max_seq_length: Maximum sequence length
        embedding_dim: Embedding dimension
        batch_size: Batch size for processing

    Returns:
        Dict with memory estimates in MB
    """
    # Estimate memory per batch (rough calculation)
    input_size = batch_size * max_seq_length * 4  # bytes for int32 tokens
    hidden_size = batch_size * max_seq_length * embedding_dim * 4  # bytes for float32
    output_size = batch_size * embedding_dim * 4  # bytes for embeddings

    batch_memory_mb = (input_size + hidden_size + output_size) / (1024 * 1024)

    # Total output memory
    total_embeddings_mb = num_sequences * embedding_dim * 4 / (1024 * 1024)
    total_attention_mb = (
        num_sequences * 12 * max_seq_length * max_seq_length * 4 / (1024 * 1024)
        if include_attention
        else 0.0
    )

    return {
        "batch_memory_mb": batch_memory_mb,
        "total_embeddings_mb": total_embeddings_mb,
        "total_attention_mb": total_attention_mb,
        "total_output_mb": total_embeddings_mb + total_attention_mb
    }


def suggest_batch_size(
    num_sequences: int,
    max_seq_length: int,
    available_memory_gb: Optional[float] = None,
    device: str = "auto"
) -> int:
    """
    Suggest optimal batch size based on available memory.

    Args:
        num_sequences: Number of sequences to process
        max_seq_length: Maximum sequence length
        available_memory_gb: Available memory in GB (auto-detected if None)
        device: Target device

    Returns:
        Suggested batch size
    """
    if available_memory_gb is None:
        if device == "cuda" and torch.cuda.is_available():
            # Use 80% of GPU memory
            available_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) * 0.8
        else:
            # Conservative estimate for CPU
            available_memory_gb = 4.0

    # Start with batch size 1 and increase until memory limit
    for batch_size in [1, 2, 4, 8, 16, 32, 64, 128]:
        memory_est = estimate_memory_usage(num_sequences, max_seq_length, batch_size=batch_size)

        if memory_est["batch_memory_mb"] > available_memory_gb * 1024:
            return max(1, batch_size // 2)

    return 32  # Default fallback


def load_dnabert_model(
    model_path: Path,
    config: Dict[str, Any],
    device: torch.device,
    repo_path: Optional[Path] = None
) -> Tuple[Any, Any]:
    """
    Load DNABERT model and tokenizer with error handling.

    Args:
        model_path: Path to DNABERT model directory
        config: Configuration dict with model parameters
        device: Target device
        repo_path: Path to DNABERT repository (auto-detected if None)

    Returns:
        (model, tokenizer) tuple
    """
    # Auto-detect repo path if not provided
    if repo_path is None:
        script_dir = Path(__file__).parent.parent.parent
        repo_path = script_dir / "repo" / "DNABERT" / "src"

    if not repo_path.exists():
        raise RuntimeError(f"DNABERT repository not found at {repo_path}")

    # Temporarily add repo to path
    repo_str = str(repo_path)
    sys.path.insert(0, repo_str)

    try:
        from transformers import BertTokenizer, BertModel, BertConfig

        kmer = config.get("kmer", 6)
        tokenizer_path = resolve_tokenizer_path(model_path, config, repo_path)

        tokenizer = BertTokenizer.from_pretrained(
            str(tokenizer_path),
            do_lower_case=False
        )
        print(f"Loaded DNABERT-{kmer} tokenizer")

        # Load model configuration
        if (model_path / "config.json").exists():
            model_config = BertConfig.from_pretrained(str(model_path))
        else:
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
        if repo_str in sys.path:
            sys.path.remove(repo_str)


def resolve_tokenizer_path(model_path, config, repo_path=None):
    """Resolve the tokenizer directory exactly as model loading does."""
    model_path = Path(model_path)
    if repo_path is None:
        repo_path = Path(__file__).parent.parent.parent / "repo" / "DNABERT" / "src"
    else:
        repo_path = Path(repo_path)

    tokenizer_path = (
        repo_path
        / "transformers"
        / "dnabert-config"
        / "bert-config-{}".format(config.get("kmer", 6))
    )
    if not tokenizer_path.exists():
        tokenizer_path = model_path
    return tokenizer_path


def validate_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and normalize model configuration.

    Args:
        config: Raw configuration dict

    Returns:
        Validated configuration dict
    """
    validated = config.copy()

    # Validate k-mer size
    kmer = validated.get("kmer", 6)
    if kmer not in [3, 4, 5, 6]:
        raise ValueError(f"Invalid k-mer size: {kmer}. Must be 3, 4, 5, or 6")
    validated["kmer"] = kmer

    # Validate sequence length
    max_seq_length = validated.get("max_seq_length", 100)
    if max_seq_length < 10 or max_seq_length > 512:
        raise ValueError(f"Invalid max_seq_length: {max_seq_length}. Must be 10-512")
    validated["max_seq_length"] = max_seq_length

    # Validate batch size
    batch_size = validated.get("batch_size", 32)
    if batch_size < 1 or batch_size > 256:
        raise ValueError(f"Invalid batch_size: {batch_size}. Must be 1-256")
    validated["batch_size"] = batch_size

    # Validate pooling strategy
    pooling = validated.get("pooling", "cls")
    if pooling not in ["cls", "mean", "max"]:
        raise ValueError(f"Invalid pooling: {pooling}. Must be 'cls', 'mean', or 'max'")
    validated["pooling"] = pooling

    # Validate device
    device = validated.get("device", "auto")
    if device not in ["auto", "cpu", "cuda"]:
        raise ValueError(f"Invalid device: {device}. Must be 'auto', 'cpu', or 'cuda'")
    validated["device"] = device

    return validated


def get_default_model_paths(base_dir: Path) -> Dict[str, Path]:
    """
    Get default paths for DNABERT models and configs.

    Args:
        base_dir: Base directory (usually MCP root)

    Returns:
        Dict with model paths
    """
    return {
        "dnabert_3": base_dir / "examples" / "models" / "dnabert-3",
        "dnabert_4": base_dir / "examples" / "models" / "dnabert-4",
        "dnabert_5": base_dir / "examples" / "models" / "dnabert-5",
        "dnabert_6": base_dir / "examples" / "models" / "dnabert-6-real",
        "repo": base_dir / "repo" / "DNABERT" / "src",
        "configs": base_dir / "configs"
    }


def create_model_summary(model_path: Path, tokenizer_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Create summary of model capabilities and configuration.

    Args:
        model_path: Path to model directory
        tokenizer_path: Optional path to tokenizer (uses model_path if None)

    Returns:
        Model summary dict
    """
    summary = {
        "model_path": str(model_path),
        "exists": model_path.exists()
    }

    if not model_path.exists():
        return summary

    # Check for required files
    required_files = ["pytorch_model.bin", "config.json", "vocab.txt"]
    summary["files"] = {}

    for file in required_files:
        file_path = model_path / file
        summary["files"][file] = {
            "exists": file_path.exists(),
            "size_mb": file_path.stat().st_size / (1024*1024) if file_path.exists() else 0
        }

    # Load config if available
    config_file = model_path / "config.json"
    if config_file.exists():
        import json
        with open(config_file) as f:
            config = json.load(f)

        summary["config"] = {
            "hidden_size": config.get("hidden_size"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "num_attention_heads": config.get("num_attention_heads"),
            "vocab_size": config.get("vocab_size"),
            "max_position_embeddings": config.get("max_position_embeddings")
        }

    return summary
