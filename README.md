# DNABERT MCP

> Model Context Protocol server for DNA sequence analysis using pre-trained DNABERT models

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Local Usage (Scripts)](#local-usage-scripts)
- [MCP Server Installation](#mcp-server-installation)
- [Using with Claude Code](#using-with-claude-code)
- [Using with Gemini CLI](#using-with-gemini-cli)
- [Available Tools](#available-tools)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## Overview

DNABERT MCP provides powerful DNA sequence analysis capabilities through pre-trained BERT models specifically designed for genomic data. The server enables DNA sequence embedding extraction, sequence classification, and analysis of genomic variants using state-of-the-art transformer architectures.

### Features
- **DNA Sequence Embeddings**: Extract high-dimensional feature representations from DNA sequences
- **Multiple File Formats**: Support for TSV and FASTA input files
- **Batch Processing**: Handle large datasets efficiently with background job processing
- **Memory Optimization**: Automatic memory estimation and batch size optimization
- **GPU Acceleration**: CUDA and ROCm support with automatic CPU fallback
- **Job Management**: Track long-running tasks with status monitoring and result retrieval

### Key Use Cases
- **Promoter Prediction**: Fine-tune models for DNA promoter sequence classification
- **Sequence Classification**: Predict and classify DNA sequences using pre-trained models
- **Genomic Variants Analysis**: Analyze the effect of SNPs and other genomic variants
- **Motif Discovery**: Identify important DNA sequence motifs using attention patterns
- **Embedding Extraction**: Generate vector representations for downstream machine learning

### Directory Structure
```
./
├── README.md               # This file
├── env/                    # MCP server environment (Python 3.10)
├── env_py36/              # DNABERT environment (Python 3.6)
├── src/
│   ├── server.py           # MCP server with 20 tools
│   └── jobs/               # Job management system
├── scripts/
│   ├── dna_sequence_embedding.py    # Basic embedding extraction
│   ├── dna_embedding_v2.py          # Enhanced version with shared libs
│   └── lib/                         # Shared utilities (I/O, DNA, model)
├── examples/
│   └── data/               # Demo datasets
│       ├── ft/6/           # Fine-tuning data (dev.tsv, train.tsv)
│       └── pre/            # Pre-training data (6_3k.txt)
├── configs/                # Configuration files
├── tests/                  # Test framework and validation
└── repo/                   # Original DNABERT repository
```

---

## Installation

### Prerequisites
- Conda or Mamba (mamba recommended for faster installation)
- Python 3.10+ (for MCP server)
- Python 3.6 (for DNABERT compatibility)
- ~8GB disk space for environments and models

### Quick Setup

The easiest way to set up the environment is using the provided setup script:

```bash
cd dnabert_mcp
bash quick_setup.sh
```

This will automatically create both the MCP environment and the legacy DNABERT environment.
The setup pins the DNABERT source commit and dependency versions, and clones
the missing `repo/DNABERT` checkout if necessary.

### Manual Installation (Alternative)

If you prefer manual installation:

```bash
# Main environment for MCP server
mamba create -p ./env python=3.10 -y
mamba activate ./env
pip install -r requirements-main.txt

# Legacy DNABERT environment
mamba create -p ./env_py36 python=3.6.15 -y
mamba activate ./env_py36
pip install -r requirements-py36.txt
git clone https://github.com/jerryji1993/DNABERT.git repo/DNABERT
git -C repo/DNABERT checkout b6da04ec9a7d4e53efe5b33a6ce1a21c0e7ac413
pip install --editable repo/DNABERT
```

---

## Local Usage (Scripts)

You can use the scripts directly without MCP for local processing.

### Available Scripts

| Script | Description | Runtime | Use Case |
|--------|-------------|---------|----------|
| `scripts/dna_sequence_embedding.py` | Basic DNA embedding extraction | ~2 min/1K seqs | Quick analysis, testing |
| `scripts/dna_embedding_v2.py` | Enhanced version with shared library | ~2 min/1K seqs | Production use, batch processing |

### Script Examples

#### Basic Embedding Extraction

```bash
# Activate DNABERT environment
mamba activate ./env_py36

# Basic usage with small dataset
mamba run -p ./env_py36 python scripts/dna_sequence_embedding.py \
  --input examples/data/ft/6/dev.tsv \
  --output results/embeddings \
  --batch-size 4 \
  --pooling cls

# Using configuration file
mamba run -p ./env_py36 python scripts/dna_sequence_embedding.py \
  --input examples/data/ft/6/dev.tsv \
  --output results/config_test \
  --config configs/dna_embedding_config.json \
  --batch-size 8
```

**Parameters:**
- `--input, -i`: Path to TSV file with DNA sequences (required)
- `--output, -o`: New output directory; when omitted, results are returned
  in memory and no output files are written
- `--batch-size`: Processing batch size (default: 32)
- `--pooling`: Pooling strategy: "cls", "mean", "max" (default: "cls")
- `--kmer`: K-mer size: 3, 4, 5, 6 (default: 6)
- `--max-seq-length`: Maximum sequence length (default: 100)
- `--device`: Computation device: "auto", "cuda", "cpu" (default: "auto")
- `--config`: JSON configuration file (optional)

#### Enhanced Version (Recommended)

```bash
# Memory estimation before processing
mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
  --input examples/data/ft/6/train.tsv \
  --estimate-memory

# Process with enhanced features
mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
  --input examples/data/ft/6/dev.tsv \
  --output results/enhanced \
  --batch-size 4 \
  --validate-sequences \
  --device auto
```

**Additional Parameters:**
- `--estimate-memory`: Only estimate memory usage without processing
- `--validate-sequences`: Validate DNA sequences before processing (default: True)
- `--no-validate-sequences`: Explicitly disable nucleotide validation

---

## MCP Server Installation

### Option 1: Using fastmcp (Recommended)

```bash
# Install MCP server for Claude Code
mamba activate ./env
fastmcp install claude-code src/server.py --name DNABERT
```

### Option 2: Manual Installation for Claude Code

```bash
# Add MCP server to Claude Code
claude mcp add DNABERT -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify installation
claude mcp list | grep DNABERT
```

### Option 3: Configure in settings.json

Add to `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "DNABERT": {
      "command": "/absolute/path/to/dnabert_mcp/env/bin/python",
      "args": ["/absolute/path/to/dnabert_mcp/src/server.py"]
    }
  }
}
```

### Runtime Paths

The server invokes the legacy embedding scripts with an absolute Python 3.6
interpreter:

- default: `./env_py36/bin/python`
- override: `DNABERT_MCP_PY36=/absolute/path/to/env_py36/bin/python`

Output directories must not exist and must be below the project root or one of
the roots in `DNABERT_MCP_OUTPUT_ROOTS` (use the platform path separator):

```bash
export DNABERT_MCP_OUTPUT_ROOTS=/data1024/macromnex/evidence/dnabert_mcp
export DNABERT_MCP_JOBS_DIR=/data1024/macromnex/tmp/dnabert_mcp/jobs
```

The server never writes into an existing output directory.

---

## Using with Claude Code

After installing the MCP server, you can use it directly in Claude Code.

### Quick Start

```bash
# Start Claude Code
claude
```

### Example Prompts

#### Tool Discovery
```
What tools are available from DNABERT?
```

#### Basic Usage
```
Use extract_dna_embeddings_v2 with input_file @examples/data/ft/6/dev.tsv
```

#### With Custom Parameters
```
Extract embeddings from @examples/data/ft/6/dev.tsv using batch size 8 and mean pooling
```

#### Memory Estimation
```
Estimate memory usage for @examples/data/ft/6/train.tsv using extract_dna_embeddings_v2
```

#### Long-Running Tasks (Submit API)
```
Submit a background job for @examples/data/ft/6/train.tsv using submit_dna_embeddings_v2
Then check the job status and retrieve results when complete
```

#### Batch Processing
```
Process these files in batch:
- @examples/data/ft/6/dev.tsv
- @examples/data/ft/6/train.tsv
Save results to results/batch_output
```

### Using @ References

In Claude Code, use `@` to reference files and directories:

| Reference | Description |
|-----------|-------------|
| `@examples/data/ft/6/dev.tsv` | Reference the development dataset |
| `@examples/data/ft/6/train.tsv` | Reference the training dataset |
| `@configs/dna_embedding_config.json` | Reference configuration file |
| `@results/` | Reference output directory |

---

## Using with Gemini CLI

### Configuration

Register the server with the current FastMCP CLI:

```bash
mamba activate ./env
fastmcp install gemini-cli src/server.py --name DNABERT
```

Or add the server manually to `~/.gemini/settings.json`:

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "DNABERT": {
      "command": "/absolute/path/to/dnabert_mcp/env/bin/python",
      "args": ["/absolute/path/to/dnabert_mcp/src/server.py"]
    }
  }
}
```

### Example Prompts

```bash
# Start Gemini CLI
gemini

# Example prompts (same as Claude Code)
> What tools are available from DNABERT?
> Use extract_dna_embeddings_v2 with examples/data/ft/6/dev.tsv
> Submit background job for large dataset processing
```

---

## Available Tools

### Quick Operations (Sync API)

These tools return results immediately (< 10 minutes):

| Tool | Description | Suitable For | Est. Runtime |
|------|-------------|-------------|--------------|
| `extract_dna_embeddings` | Basic embedding extraction | <2K sequences | 1-5 min |
| `extract_dna_embeddings_v2` | Enhanced version with better features | <2K sequences | 1-5 min |

**Parameters for both:**
- `input_file` (required): Path to TSV file with 'sequence' column
- `output_file` (optional): New output directory for results
- `batch_size` (default: 32): Processing batch size
- `pooling` (default: "cls"): Pooling strategy ("cls", "mean", "max")
- `kmer` (default: 6): K-mer size (3, 4, 5, 6)
- `max_seq_length` (default: 100): Maximum sequence length
- `device` (default: "auto"): Computation device

**Additional v2 Parameters:**
- `validate_sequences` (default: True): Reject invalid/empty sequences; set false only for explicit exploratory use
- `estimate_memory` (default: False): Estimate without loading the model

### Long-Running Tasks (Submit API)

These tools return a job_id for tracking (> 10 minutes):

| Tool | Description | Suitable For |
|------|-------------|-------------|
| `submit_dna_embeddings` | Background basic embedding extraction | >5K sequences |
| `submit_dna_embeddings_v2` | Background enhanced embedding extraction | >5K sequences |
| `submit_batch_dna_embeddings` | Process multiple files in single job | Multiple files |

**Additional Submit Parameters:**
- `output_dir` (optional): Directory to save all outputs
- `output_dir` must not exist and must be inside a configured output root
- `job_name` (optional): Custom name for tracking
- `input_files` (batch only): List of input files

### Job Management Tools

| Tool | Description |
|------|-------------|
| `get_job_status` | Check job progress with job_id |
| `get_job_result` | Get results when job is completed |
| `get_job_log` | View execution logs with optional tail limit |
| `cancel_job` | Cancel running job |
| `list_jobs` | List all jobs with optional status filter |

### Placeholder Tools (Future Implementation)

These tools raise MCP protocol errors prefixed with `NOT_IMPLEMENTED`, rather
than reporting a successful call or an unrelated dependency failure:

- `generate_dna_sequences` - DNA sequence generation from prompts
- `predict_variant_effects` - Genomic variant pathogenicity prediction
- `score_sequences` - DNA sequence quality scoring
- `submit_dna_generation` - Background DNA sequence generation
- `submit_variant_effect_prediction` - Background variant-effect prediction
- `submit_sequence_embeddings` - Background layer-specific embedding extraction
- `submit_sequence_scoring` - Background large-scale sequence scoring
- `submit_phage_genome_design` - Background phage genome design
- `submit_batch_dna_generation` - Background batch DNA generation
- `submit_batch_sequence_analysis` - Background combined sequence analysis

---

## Examples

### Example 1: Quick Embedding Analysis

**Goal:** Extract embeddings from a small dataset for exploratory analysis

**Using Script:**
```bash
mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
  --input examples/data/ft/6/dev.tsv \
  --output results/quick_analysis \
  --batch-size 4 \
  --pooling cls
```

**Using MCP (in Claude Code):**
```
Use extract_dna_embeddings_v2 to process @examples/data/ft/6/dev.tsv with batch size 4 and save results to results/quick_analysis
```

**Expected Output:**
- `embeddings.npy`: 1,000 × 768 embedding matrix
- `sequence_metadata.csv`: Sequence information with indices
- `extraction_params.json`: Configuration, timing, input/model/tokenizer
  checksums, resolved device, and pinned revision provenance

### Example 2: Large Dataset Processing

**Goal:** Process the full training dataset with background job

**Using Script:**
```bash
# Memory estimation first
mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
  --input examples/data/ft/6/train.tsv \
  --estimate-memory

# Process with optimized settings
mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
  --input examples/data/ft/6/train.tsv \
  --output results/large_dataset \
  --batch-size 8
```

**Using MCP (in Claude Code):**
```
First estimate memory for @examples/data/ft/6/train.tsv using extract_dna_embeddings_v2 with estimate_memory True

Then submit background job for @examples/data/ft/6/train.tsv using submit_dna_embeddings_v2 with output_dir "results/large_dataset"

Check job status and retrieve results when complete
```

### Example 3: Batch Processing

**Goal:** Process multiple files at once

**Using Script:**
```bash
for f in examples/data/ft/6/*.tsv; do
  echo "Processing $f"
  mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
    --input "$f" \
    --output "results/batch/$(basename "$f" .tsv)" \
    --batch-size 6
done
```

**Using MCP (in Claude Code):**
```
Submit batch processing for files:
- @examples/data/ft/6/dev.tsv
- @examples/data/ft/6/train.tsv
Save all results to results/batch_processing
```

### Example 4: Memory-Constrained Processing

**Goal:** Process data on a machine with limited memory

**Using Script:**
```bash
mamba run -p ./env_py36 python scripts/dna_embedding_v2.py \
  --input examples/data/ft/6/train.tsv \
  --output results/memory_constrained \
  --batch-size 2 \
  --max-seq-length 50 \
  --device cpu
```

**Using MCP (in Claude Code):**
```
Process @examples/data/ft/6/train.tsv using extract_dna_embeddings_v2 with:
- batch_size 2
- max_seq_length 50
- device cpu
Save results to results/memory_constrained
```

---

## Demo Data

The `examples/data/` directory contains validated sample datasets:

| File | Size | Sequences | Description | Use Case |
|------|------|-----------|-------------|----------|
| `ft/6/dev.tsv` | 675 KB | 1,000 | Development/test set | Quick testing, debugging |
| `ft/6/train.tsv` | 21.8 MB | 32,366 | Training dataset | Production analysis |
| `pre/6_3k.txt` | 5.2 MB | 3,000+ | Pre-training k-mers | Advanced model training |

### Data Format

**TSV Format (ft/ directory):**
```
sequence	label
GTGGGG TGGGGA GGGGAG GGGAGG GGAGGG...	0
GTGTGG TGTGGG GTGGGA TGGGAT GGGATC...	0
```

- Column 1: `sequence` - Space-separated k-mer tokens (k=6)
- Column 2: `label` - Binary classification label (0 or 1)

**TXT Format (pre/ directory):**
```
GTGGGG TGGGGA GGGGAG GGGAGG GGAGGG
TGGGGA GGGGAG GGGAGG GGAGGG GAGGGA
```
- Raw k-mer sequences for pre-training

---

## Configuration Files

The `configs/` directory contains configuration templates:

### dna_embedding_config.json

Complete configuration for DNA embedding extraction:

```json
{
  "_description": "Configuration for DNA sequence embedding extraction using DNABERT",

  "model": {
    "kmer": 6,
    "model_path": "examples/models/dnabert-6-real",
    "device": "auto"
  },

  "processing": {
    "max_seq_length": 100,
    "batch_size": 32,
    "pooling": "cls"
  },

  "output": {
    "save_format": "npy"
  }
}
```

**Key Parameters:**
- `model.kmer`: K-mer size (3, 4, 5, 6) - must match pre-trained model
- `processing.batch_size`: Number of sequences processed simultaneously
- `processing.pooling`: Embedding aggregation strategy
- `output.save_format`: `npy` or `csv`

---

## Troubleshooting

### Environment Issues

**Problem:** Environment not found
```bash
# Recreate environments
mamba create -p ./env python=3.10 -y
mamba create -p ./env_py36 python=3.6 -y

# Reinstall dependencies (see Installation section)
```

**Problem:** Import errors in DNABERT environment
```bash
# Verify DNABERT installation
mamba run -p ./env_py36 python -c "from repo.DNABERT.src.transformers import BertModel; print('✅ DNABERT working')"

# Reinstall DNABERT if needed
mamba activate ./env_py36
cd repo/DNABERT && pip install --editable . && cd ../..
```

### MCP Issues

**Problem:** Server not found in Claude Code
```bash
# Check MCP registration
claude mcp list | grep DNABERT

# Re-register if needed
claude mcp remove DNABERT
claude mcp add DNABERT -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify with development server
mamba activate ./env
fastmcp dev --server-spec src/server.py
```

**Problem:** Tools not working properly
```bash
# Test server directly
mamba run -p ./env python -c "
from src.server import mcp
tools = list(mcp.list_tools().keys())
print(f'Found {len(tools)} tools: {tools[:5]}...')
"

# Validate script functionality
python tests/validate_mcp_functionality.py
```

### Job Issues

**Problem:** Job stuck in pending status
```bash
# Check job directory
ls -la jobs/

# View job details
ls jobs/*/
cat jobs/*/job.log
```

**Problem:** Job failed with error
```
Use get_job_log with job_id "<job_id>" and tail 50 to see detailed error information
```

**Problem:** Out of memory errors
```bash
# Reduce batch size
--batch-size 2

# Use CPU instead of GPU
--device cpu

# Reduce sequence length
--max-seq-length 50
```

### Model Issues

**Problem:** DNABERT model not found
```bash
# Download pre-trained model
mamba run -p ./env_py36 python download_model.py

# Optional mirror (checksum verification is mandatory)
HF_ENDPOINT=https://hf-mirror.com mamba run -p ./env_py36 python download_model.py

# Verify model path in config
grep model_path configs/dna_embedding_config.json
```

**Problem:** CUDA out of memory
```bash
# Force CPU usage
--device cpu

# Reduce batch size
--batch-size 1

# Check GPU memory
nvidia-smi  # if NVIDIA GPU available
```

### Data Issues

**Problem:** Invalid input file format
```bash
# Check file format
head -3 your_file.tsv

# Expected format:
# sequence	label
# GTGGGG TGGGGA GGGGAG ...	0
```

**Problem:** DNA sequence validation errors
```bash
# Use validation in v2
--validate-sequences

# Check for invalid characters (should only be A, T, C, G, and spaces)
grep -v "^[ATCG ]*\t[01]$" your_file.tsv
```

---

## Development

### Running Tests

```bash
# Activate main environment
mamba activate ./env

# Run automated validation
python tests/validate_mcp_functionality.py

# Test specific components
python tests/test_server_functions.py
python tests/test_sync_tool.py
```

### Starting Dev Server

```bash
# Run MCP server in development mode
mamba activate ./env
fastmcp dev --server-spec src/server.py

# Server will start on http://localhost:6277 with MCP inspector
```

### Performance Monitoring

```bash
# Monitor job execution
tail -f jobs/*/job.log

# Check system resources
htop  # CPU and memory usage
nvidia-smi  # GPU usage (if available)
```

---

## License

This project is based on the original DNABERT implementation. Please refer to the original repository for licensing details.

## Credits

Based on **DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome**

- **Original Repository**: [DNABERT](https://github.com/jerryji1993/DNABERT)
- **Paper**: [Nucleic Acids Research, 2021](https://doi.org/10.1093/nar/gkab112)
- **Authors**: Yanrong Ji, Zhihan Zhou, Han Liu, Ramana V Davuluri

## Support

For issues and questions:
1. Check this README and troubleshooting section
2. Run the validation tests in `tests/`
3. Review the detailed documentation in `reports/`
4. Create an issue in the repository for bugs or feature requests
