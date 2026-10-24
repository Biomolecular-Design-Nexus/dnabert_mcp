#!/usr/bin/env python3
"""MCP Server for DNABERT

Provides both synchronous and asynchronous (submit) APIs for DNA sequence embedding extraction.
"""

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pathlib import Path
from typing import Annotated, Optional, List, Dict, Any, Literal
import os
import subprocess
import sys
import json

from pydantic import Field

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"

# Add paths for imports
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager
from loguru import logger
from common import (
    resolve_py36_interpreter,
    resolve_sync_bridge,
    validate_output_directory,
)

# Configure logger
logger.remove()  # Remove default handler
logger.add(sys.stderr, format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>", level="INFO")

# Create MCP server
mcp = FastMCP("DNABERT")

PoolingMethod = Literal["cls", "mean", "max"]
KmerSize = Literal[3, 4, 5, 6]
DeviceName = Literal["auto", "cuda", "cpu"]
JobStatusFilter = Literal["pending", "running", "completed", "failed", "cancelled"]
JobId = Annotated[str, Field(pattern=r"^[0-9a-f]{8}$")]
BatchSize = Annotated[int, Field(ge=1, le=256)]
MaxSequenceLength = Annotated[int, Field(ge=10, le=512)]


def _run_sync_embedding(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Run an embedding tool in the documented Python 3.6 environment."""
    input_file = Path(arguments["input_file"]).expanduser()
    if not input_file.is_file():
        raise ToolError(f"Input file not found: {input_file}")

    output_file = arguments.get("output_file")
    if output_file:
        validate_output_directory(output_file, must_be_new=True)

    try:
        interpreter = resolve_py36_interpreter()
        bridge = resolve_sync_bridge()
    except RuntimeError as exc:
        raise ToolError(str(exc)) from exc

    request = {"tool": tool_name, "arguments": arguments}
    timeout_seconds = float(os.environ.get("DNABERT_MCP_SYNC_TIMEOUT", "1800"))
    try:
        completed = subprocess.run(
            [str(interpreter), str(bridge)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"Embedding process timed out after {timeout_seconds}s") from exc
    except OSError as exc:
        raise ToolError(f"Failed to start embedding process: {exc}") from exc

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise ToolError(
            f"Embedding process failed with exit code {completed.returncode}: {detail}"
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise ToolError(f"Embedding process returned invalid JSON: {detail}") from exc
    if result.get("status") == "error":
        raise ToolError(result.get("error", "Embedding failed"))
    return result

# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: JobId) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)

@mcp.tool()
def get_job_result(job_id: JobId) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)

@mcp.tool()
def get_job_log(job_id: JobId, tail: Annotated[int, Field(ge=0)] = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)

@mcp.tool()
def cancel_job(job_id: JobId) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)

@mcp.tool()
def list_jobs(status: Optional[JobStatusFilter] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)

# ==============================================================================
# Synchronous Tools (for fast operations < 10 min)
# ==============================================================================

@mcp.tool()
def generate_dna_sequences(
    prompts: List[str],
    tokens: int = 100,
    species: Optional[str] = None,
    output_file: Optional[str] = None
) -> dict:
    """
    Generate DNA sequences from prompts using Evo2 models.

    Fast operation suitable for generating short sequences (<1000 bases).
    For large-scale generation, use submit_dna_generation.

    Args:
        prompts: List of DNA sequence prompts for generation
        tokens: Number of tokens to generate per prompt (default: 100)
        species: Optional species name for phylogenetic context
        output_file: Optional path to save sequences as FASTA

    Returns:
        Dictionary with generated sequences and metadata
    """
    try:
        # Import the script's main function
        from dna_sequence_embedding import run_dna_embedding

        # For now, return a placeholder - this would be implemented with actual generation logic
        return {
            "status": "error",
            "error": "DNA sequence generation not yet implemented. Use extract_dna_embeddings for existing sequences."
        }
    except Exception as e:
        logger.error(f"DNA generation failed: {e}")
        return {"status": "error", "error": str(e)}

@mcp.tool()
def predict_variant_effects(
    variants_file: str,
    reference_file: Optional[str] = None,
    output_file: Optional[str] = None,
    max_variants: int = 100
) -> dict:
    """
    Predict variant pathogenicity effects for small variant sets.

    Fast operation suitable for <100 variants. For large variant sets,
    use submit_variant_effect_prediction.

    Args:
        variants_file: Path to CSV/Excel file with variants (position, ref, alt columns)
        reference_file: Optional path to reference sequence FASTA file
        output_file: Optional path to save predictions as CSV
        max_variants: Maximum number of variants to process (safety limit)

    Returns:
        Dictionary with variant predictions and pathogenicity scores
    """
    return {
        "status": "error",
        "error": "Variant effect prediction not yet implemented. Use extract_dna_embeddings for sequence analysis."
    }

@mcp.tool()
def score_sequences(
    sequences_file: str,
    output_file: Optional[str] = None,
    normalize: bool = False,
    max_sequences: int = 50
) -> dict:
    """
    Score DNA sequences for quality assessment (small batches).

    Fast operation suitable for <50 sequences. For large-scale scoring,
    use submit_sequence_scoring.

    Args:
        sequences_file: Path to FASTA file with DNA sequences
        output_file: Optional path to save scores as CSV
        normalize: Whether to normalize scores
        max_sequences: Maximum number of sequences to process

    Returns:
        Dictionary with sequence likelihood scores and statistics
    """
    return {
        "status": "error",
        "error": "Sequence scoring not yet implemented. Use extract_dna_embeddings for sequence analysis."
    }

@mcp.tool()
def extract_dna_embeddings(
    input_file: str,
    output_file: Optional[str] = None,
    batch_size: BatchSize = 32,
    pooling: PoolingMethod = "cls",
    kmer: KmerSize = 6,
    max_seq_length: MaxSequenceLength = 100,
    device: DeviceName = "auto"
) -> dict:
    """
    Extract DNA sequence embeddings using DNABERT (fast operation for <1000 sequences).

    This is the main working tool from the extracted scripts. For large datasets
    or multiple files, use submit_dna_embeddings for async processing.

    Args:
        input_file: Path to TSV file with DNA sequences (must have 'sequence' column)
        output_file: Optional output directory to save results
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy - "cls", "mean", or "max" (default: "cls")
        kmer: K-mer size for DNABERT - 3, 4, 5, or 6 (default: 6)
        max_seq_length: Maximum sequence length to process (default: 100)
        device: Device to use - "auto", "cuda", or "cpu" (default: "auto")

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - embeddings_shape: Shape of extracted embeddings [N, 768]
        - num_sequences: Number of sequences processed
        - output_files: Dict of saved file paths (if output_file provided)
        - config: Configuration used
        - error: Error message (if status is "error")

    Example:
        extract_dna_embeddings("examples/data/ft/6/dev.tsv", "results/embeddings")
    """
    return _run_sync_embedding(
        "dna_sequence_embedding",
        {
            "input_file": input_file,
            "output_file": output_file,
            "batch_size": batch_size,
            "pooling": pooling,
            "kmer": kmer,
            "max_seq_length": max_seq_length,
            "device": device,
        },
    )

@mcp.tool()
def extract_dna_embeddings_v2(
    input_file: str,
    output_file: Optional[str] = None,
    batch_size: BatchSize = 32,
    pooling: PoolingMethod = "cls",
    kmer: KmerSize = 6,
    max_seq_length: MaxSequenceLength = 100,
    device: DeviceName = "auto",
    estimate_memory: bool = False,
    validate_sequences: bool = True
) -> dict:
    """
    Extract DNA sequence embeddings using enhanced DNABERT script with shared library.

    Enhanced version with better memory management and file format support.
    For large datasets, use submit_dna_embeddings_v2 for async processing.

    Args:
        input_file: Path to TSV or FASTA file with DNA sequences
        output_file: Optional output directory to save results
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy - "cls", "mean", or "max" (default: "cls")
        kmer: K-mer size for DNABERT - 3, 4, 5, or 6 (default: 6)
        max_seq_length: Maximum sequence length to process (default: 100)
        device: Device to use - "auto", "cuda", or "cpu" (default: "auto")
        estimate_memory: If True, only estimate memory usage without processing
        validate_sequences: Whether to validate DNA sequences before processing

    Returns:
        Dictionary with results or memory estimates
    """
    return _run_sync_embedding(
        "dna_embedding_v2",
        {
            "input_file": input_file,
            "output_file": output_file,
            "batch_size": batch_size,
            "pooling": pooling,
            "kmer": kmer,
            "max_seq_length": max_seq_length,
            "device": device,
            "estimate_memory": estimate_memory,
            "validate_sequences": validate_sequences,
        },
    )

# ==============================================================================
# Submit Tools (for long-running operations > 10 min)
# ==============================================================================

@mcp.tool()
def submit_dna_generation(
    prompts: List[str],
    tokens: int = 1000,
    species: Optional[str] = None,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit DNA sequence generation for background processing.

    This operation may take more than 10 minutes for large sequences.
    Use get_job_status() to monitor progress and get_job_result() to retrieve results.

    Args:
        prompts: List of DNA sequence prompts for generation
        tokens: Number of tokens to generate per prompt (default: 1000)
        species: Optional species name for phylogenetic context
        output_dir: Directory to save outputs
        job_name: Optional name for the job (for easier tracking)

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check progress
        - get_job_result(job_id) to get results when completed
        - get_job_log(job_id) to see execution logs
    """
    return {
        "status": "error",
        "error": "DNA sequence generation not yet implemented. Use submit_dna_embeddings for existing sequences."
    }

@mcp.tool()
def submit_variant_effect_prediction(
    variants_file: str,
    reference_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit variant effect prediction for large variant sets (background processing).

    This operation may take more than 10 minutes for large variant sets.
    Suitable for processing hundreds to thousands of variants.

    Args:
        variants_file: Path to CSV/Excel file with variants
        reference_file: Optional path to reference sequence FASTA file
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the prediction job
    """
    return {
        "status": "error",
        "error": "Variant effect prediction not yet implemented. Use submit_dna_embeddings for sequence analysis."
    }

@mcp.tool()
def submit_sequence_embeddings(
    sequences_file: str,
    layer: str = "blocks.26",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit sequence embeddings extraction for background processing.

    This operation extracts deep learning embeddings from DNA sequences.
    Can take >10 minutes for large sequence sets.

    Args:
        sequences_file: Path to FASTA file with DNA sequences
        layer: Model layer to extract embeddings from (default: blocks.26)
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the embeddings extraction
    """
    return {
        "status": "error",
        "error": "Sequence embeddings layer extraction not yet implemented. Use submit_dna_embeddings for standard embeddings."
    }

@mcp.tool()
def submit_sequence_scoring(
    sequences_file: str,
    normalize: bool = True,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit large-scale sequence scoring for background processing.

    This operation scores hundreds to thousands of DNA sequences.
    Can take >10 minutes for large sequence sets.

    Args:
        sequences_file: Path to FASTA file with DNA sequences
        normalize: Whether to normalize scores
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the scoring job
    """
    return {
        "status": "error",
        "error": "Large-scale sequence scoring not yet implemented. Use submit_dna_embeddings for embeddings-based analysis."
    }

@mcp.tool()
def submit_dna_embeddings(
    input_file: str,
    batch_size: BatchSize = 32,
    pooling: PoolingMethod = "cls",
    kmer: KmerSize = 6,
    max_seq_length: MaxSequenceLength = 100,
    device: DeviceName = "auto",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit DNA embedding extraction for background processing (large datasets).

    This operation extracts embeddings for large datasets that take >10 minutes.
    Suitable for thousands of sequences or multiple large files.

    Args:
        input_file: Path to TSV file with DNA sequences
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy (default: "cls")
        kmer: K-mer size (default: 6)
        max_seq_length: Maximum sequence length (default: 100)
        device: Device to use (default: "auto")
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the embedding extraction
    """
    script_path = str(SCRIPTS_DIR / "dna_sequence_embedding.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": input_file,
            "batch_size": batch_size,
            "pooling": pooling,
            "kmer": kmer,
            "max_seq_length": max_seq_length,
            "device": device
        },
        job_name=job_name or f"dna_embeddings_{Path(input_file).stem}",
        output_dir=output_dir,
    )

@mcp.tool()
def submit_dna_embeddings_v2(
    input_file: str,
    batch_size: BatchSize = 32,
    pooling: PoolingMethod = "cls",
    kmer: KmerSize = 6,
    max_seq_length: MaxSequenceLength = 100,
    device: DeviceName = "auto",
    validate_sequences: bool = True,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit enhanced DNA embedding extraction for background processing.

    Uses the enhanced version with shared library and better memory management.
    For large datasets that take >10 minutes to process.

    Args:
        input_file: Path to TSV or FASTA file with DNA sequences
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy (default: "cls")
        kmer: K-mer size (default: 6)
        max_seq_length: Maximum sequence length (default: 100)
        device: Device to use (default: "auto")
        validate_sequences: Whether to validate DNA sequences
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the enhanced embedding extraction
    """
    script_path = str(SCRIPTS_DIR / "dna_embedding_v2.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": input_file,
            "batch_size": batch_size,
            "pooling": pooling,
            "kmer": kmer,
            "max_seq_length": max_seq_length,
            "device": device,
            "validate_sequences": validate_sequences
        },
        job_name=job_name or f"dna_embeddings_v2_{Path(input_file).stem}",
        output_dir=output_dir,
    )

# ==============================================================================
# Batch Processing Tools
# ==============================================================================

@mcp.tool()
def submit_phage_genome_design(
    reference_file: str,
    num_designs: int = 5,
    target_length: int = 5000,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit novel phage genome design for background processing.

    This operation designs novel bacteriophage genomes based on a reference.
    Can take >10 minutes depending on design complexity.

    Args:
        reference_file: Path to reference genome FASTA file
        num_designs: Number of genome designs to generate (default: 5)
        target_length: Target length for designed genomes (default: 5000)
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the design job
    """
    return {
        "status": "error",
        "error": "Phage genome design not yet implemented. This would require additional genome generation models."
    }

@mcp.tool()
def submit_batch_dna_generation(
    prompt_files: List[str],
    tokens: int = 500,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch DNA generation for multiple prompt files.

    Processes multiple prompt files in a single job. Suitable for:
    - Processing many prompt sets at once
    - Large-scale DNA generation
    - Parallel processing of independent prompts

    Args:
        prompt_files: List of files containing prompts (one per line)
        tokens: Number of tokens to generate per prompt
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch job
    """
    return {
        "status": "error",
        "error": "Batch DNA generation not yet implemented. Use submit_batch_dna_embeddings for existing sequences."
    }

@mcp.tool()
def submit_batch_sequence_analysis(
    sequence_files: List[str],
    analysis_type: str = "all",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch sequence analysis (scoring + embeddings) for multiple files.

    Processes multiple sequence files with comprehensive analysis.
    Runs both scoring and embeddings extraction for each file.

    Args:
        sequence_files: List of FASTA files to analyze
        analysis_type: Type of analysis - "scoring", "embeddings", or "all"
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch analysis
    """
    return {
        "status": "error",
        "error": "Batch sequence analysis not yet implemented. Use submit_batch_dna_embeddings for embeddings on multiple files."
    }

@mcp.tool()
def submit_batch_dna_embeddings(
    input_files: List[str],
    batch_size: BatchSize = 32,
    pooling: PoolingMethod = "cls",
    kmer: KmerSize = 6,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch DNA embedding extraction for multiple sequence files.

    Processes multiple TSV/FASTA files with DNA embedding extraction.
    Each file is processed with the same parameters.

    Args:
        input_files: List of TSV/FASTA files with DNA sequences
        batch_size: Batch size for processing each file
        pooling: Pooling strategy for all files
        kmer: K-mer size for all files
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch embedding extraction
    """
    if not input_files:
        return {"status": "error", "error": "No input files provided"}

    script_path = str(SCRIPTS_DIR / "batch_dna_embedding.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input_files": input_files,
            "batch_size": batch_size,
            "pooling": pooling,
            "kmer": kmer,
        },
        job_name=job_name or f"batch_embeddings_{len(input_files)}_files",
        output_dir=output_dir,
    )

# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    logger.info(f"Starting DNABERT MCP Server")
    logger.info(f"Scripts directory: {SCRIPTS_DIR}")
    logger.info(f"Jobs directory: {job_manager.jobs_dir}")
    mcp.run()
