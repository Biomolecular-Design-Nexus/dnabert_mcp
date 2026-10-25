# Step 6: MCP Tools Documentation

## Server Information
- **Server Name**: DNABERT
- **Version**: 1.0.0
- **Created Date**: 2025-12-24
- **Server Path**: `src/server.py`
- **Package Manager**: mamba (preferred over conda)
- **Main Environment**: `env_py36` (contains DNABERT dependencies)
- **MCP Dependencies Environment**: `env` (contains fastmcp, loguru)

## Architecture Overview

The MCP server provides both **synchronous** and **asynchronous** APIs for DNA sequence analysis:

- **Sync API**: Fast operations completing in <10 minutes (direct function calls)
- **Submit API**: Long-running operations >10 minutes (job queue with status tracking)
- **Job Management**: Persistent job queue with status, results, logs, and cancellation

## Job Management Tools

All async operations use these tools for tracking and management:

| Tool | Description | Parameters | Returns |
|------|-------------|-------------|---------|
| `get_job_status` | Check job progress | `job_id: str` | Status, timestamps, errors |
| `get_job_result` | Get completed job results | `job_id: str` | Output files and results |
| `get_job_log` | View job execution logs | `job_id: str, tail: int = 50` | Log lines, total count |
| `cancel_job` | Cancel running job | `job_id: str` | Success/error message |
| `list_jobs` | List all jobs | `status: str = None` | Job list with filtering |

## Sync Tools (Fast Operations < 10 min)

### Working Tools (Ready for Use)

#### extract_dna_embeddings
- **Description**: Extract DNA sequence embeddings using DNABERT (basic version)
- **Source Script**: `scripts/dna_sequence_embedding.py`
- **Estimated Runtime**: ~2 minutes for 1000 sequences
- **Suitable For**: Small to medium datasets (<5000 sequences)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to TSV file with 'sequence' column |
| output_file | str | No | None | Output directory for results |
| batch_size | int | No | 32 | Batch size for processing |
| pooling | str | No | "cls" | Pooling strategy ("cls", "mean", "max") |
| kmer | int | No | 6 | K-mer size (3, 4, 5, 6) |
| max_seq_length | int | No | 100 | Maximum sequence length |
| device | str | No | "auto" | Device ("auto", "cuda", "cpu") |

**Returns:**
```json
{
  "status": "success",
  "embeddings_shape": [1000, 768],
  "num_sequences": 1000,
  "output_files": {
    "embeddings": "/path/to/embeddings.npy",
    "metadata": "/path/to/sequence_metadata.csv",
    "params": "/path/to/extraction_params.json"
  },
  "config": {...},
  "processing_time": 2.3
}
```

**Example:**
```
Use extract_dna_embeddings with input_file "examples/data/ft/6/dev.tsv" and output_file "results/embeddings"
```

---

#### extract_dna_embeddings_v2
- **Description**: Enhanced DNA embeddings with shared library and better memory management
- **Source Script**: `scripts/dna_embedding_v2.py`
- **Estimated Runtime**: ~2 minutes for 1000 sequences
- **Suitable For**: Small to medium datasets with enhanced features

**Additional Parameters (beyond basic version):**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| estimate_memory | bool | False | Only estimate memory usage |
| validate_sequences | bool | True | Validate DNA sequences before processing |

**Enhanced Features:**
- Supports both TSV and FASTA input formats
- Automatic file format detection
- Memory usage estimation
- Sequence validation
- Better error handling

**Example:**
```
Use extract_dna_embeddings_v2 with input_file "sequences.fasta" and estimate_memory True
```

### Placeholder Tools (Future Implementation)

All placeholder tools remain visible in `tools/list`, but calls raise an MCP
protocol error with `isError=true` and a message beginning `NOT_IMPLEMENTED:`.

#### `generate_dna_sequences`
- **Status**: ❌ Not implemented
- **Description**: Would generate DNA sequences from prompts
- **Current Response**: `NOT_IMPLEMENTED` protocol error directing to existing tools

#### `predict_variant_effects`
- **Status**: ❌ Not implemented
- **Description**: Would predict variant pathogenicity
- **Current Response**: `NOT_IMPLEMENTED` protocol error directing to existing tools

#### `score_sequences`
- **Status**: ❌ Not implemented
- **Description**: Would score DNA sequences for quality
- **Current Response**: `NOT_IMPLEMENTED` protocol error directing to existing tools

---

## Submit Tools (Long Operations > 10 min)

### Working Tools (Ready for Use)

#### submit_dna_embeddings
- **Description**: Submit basic DNA embedding extraction for background processing
- **Source Script**: `scripts/dna_sequence_embedding.py`
- **Estimated Runtime**: >10 minutes for large datasets
- **Supports Batch**: ❌ No (single file)
- **Environment**: `env_py36` (mamba run)

**Parameters:** Same as `extract_dna_embeddings` plus:
| Name | Type | Default | Description |
|------|------|---------|-------------|
| output_dir | str | None | Directory to save outputs |
| job_name | str | auto | Custom job name for tracking |

**Returns:**
```json
{
  "status": "submitted",
  "job_id": "abc12345",
  "message": "Job submitted. Use get_job_status('abc12345') to check progress."
}
```

**Example:**
```
1. Submit: submit_dna_embeddings with input_file "large_dataset.tsv" and job_name "large_analysis"
   → Returns: {"job_id": "abc123", "status": "submitted"}

2. Check: get_job_status with job_id "abc123"
   → Returns: {"status": "running", "started_at": "...", ...}

3. Get result: get_job_result with job_id "abc123"
   → Returns: {"status": "success", "result": {"output_directory": "...", "files": {...}}}
```

---

#### submit_dna_embeddings_v2
- **Description**: Submit enhanced DNA embedding extraction for background processing
- **Source Script**: `scripts/dna_embedding_v2.py`
- **Estimated Runtime**: >10 minutes for large datasets
- **Supports Batch**: ❌ No (single file)
- **Environment**: `env_py36` (mamba run)

**Additional Features:**
- Enhanced error handling
- Memory estimation
- Better file format support

---

#### submit_batch_dna_embeddings
- **Description**: Submit batch DNA embedding extraction for multiple files
- **Source Script**: `scripts/dna_embedding_v2.py` (in batch mode)
- **Estimated Runtime**: >10 minutes for multiple files
- **Supports Batch**: ✅ Yes (multiple files)
- **Environment**: `env_py36` (mamba run)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_files | List[str] | Yes | - | List of TSV/FASTA files |
| batch_size | int | No | 32 | Batch size for each file |
| pooling | str | No | "cls" | Pooling strategy |
| kmer | int | No | 6 | K-mer size |
| output_dir | str | No | None | Directory for all outputs |
| job_name | str | No | auto | Custom job name |

**Example:**
```
Submit batch processing with input_files ["file1.tsv", "file2.fasta", "file3.tsv"]
→ Processes all files in a single job with consistent parameters
```

### Placeholder Tools (Future Implementation)

The following submit tools raise `NOT_IMPLEMENTED` MCP protocol errors:

- `submit_dna_generation` - DNA sequence generation
- `submit_variant_effect_prediction` - Variant effect prediction
- `submit_sequence_embeddings` - Layer-specific embeddings
- `submit_sequence_scoring` - Large-scale sequence scoring
- `submit_phage_genome_design` - Novel phage genome design
- `submit_batch_dna_generation` - Batch DNA generation
- `submit_batch_sequence_analysis` - Comprehensive batch analysis

---

## Workflow Examples

### Quick Analysis (Sync)
For small datasets that complete quickly:

```
1. Single file analysis:
   Use extract_dna_embeddings with input_file "examples/data/ft/6/dev.tsv"
   → Returns results immediately (1-2 minutes)

2. Memory estimation:
   Use extract_dna_embeddings_v2 with input_file "large_file.tsv" and estimate_memory True
   → Returns memory estimates without processing
```

### Large Dataset Processing (Async)
For datasets that take >10 minutes:

```
1. Submit job:
   Use submit_dna_embeddings with input_file "large_dataset.tsv" and job_name "production_analysis"
   → Returns: {"job_id": "job123", "status": "submitted"}

2. Monitor progress:
   Use get_job_status with job_id "job123"
   → Returns: {"status": "running", "started_at": "2025-12-24T10:00:00", ...}

3. View logs (optional):
   Use get_job_log with job_id "job123" and tail 20
   → Returns: {"log_lines": ["Processing batch 1/50...", ...]}

4. Get results when completed:
   Use get_job_result with job_id "job123"
   → Returns: {"status": "success", "result": {"output_directory": "/path", "files": {...}}}
```

### Batch Processing (Multiple Files)
For processing multiple files efficiently:

```
1. Submit batch job:
   Use submit_batch_dna_embeddings with input_files ["data1.tsv", "data2.fasta", "data3.tsv"]
   → Processes all files with same parameters in one job

2. Monitor and retrieve as above using job management tools
```

---

## Error Handling

Business errors from implemented tools return structured error responses:

```json
{
  "status": "error",
  "error": "Detailed error message"
}
```

**Common Error Types:**
- **File not found**: Input file doesn't exist
- **Invalid input**: Malformed TSV/FASTA or missing required columns
- **Model not found**: DNABERT model not available
- **Memory error**: Insufficient memory for processing
- **Device error**: CUDA/GPU issues
- **Job not found**: Invalid job_id provided
- **Not implemented**: Placeholder tools raise a protocol-level `ToolError`
  with `isError=true` and a `NOT_IMPLEMENTED:` message prefix

---

## Configuration

### Default Configuration
The server uses configuration from `configs/dna_embedding_config.json`:

```json
{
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
    "save_format": "npy",
    "include_attention": true
  }
}
```

### Environment Configuration
- **Main Server**: Runs in `env` environment (Python 3.10, fastmcp, loguru)
- **Script Execution**: Uses `env_py36` environment (Python 3.6, torch 1.7.1, DNABERT dependencies)
- **Job Directory**: `jobs/` for persistent job storage
- **Output Directory**: User-specified; omission performs no writes

---

## Performance Characteristics

### Sync Operations
| Dataset Size | Sequences | Estimated Time | Memory Usage | Recommended API |
|--------------|-----------|----------------|--------------|-----------------|
| Small | <500 | <1 min | <1 GB | Sync |
| Medium | 500-2000 | 1-5 min | 1-3 GB | Sync |
| Large | 2000-5000 | 5-10 min | 3-6 GB | Sync (borderline) |
| Very Large | >5000 | >10 min | >6 GB | Submit |

### Async Operations
- **Suitable for**: >5000 sequences, multiple files, production workflows
- **Benefits**: Non-blocking execution, progress monitoring, result persistence
- **Overhead**: Additional job management, slightly longer startup time

### Batch Processing
- **Efficiency**: Processes multiple files with shared model loading
- **Memory**: Reuses model between files (more efficient than separate jobs)
- **Monitoring**: Single job ID for multiple file processing

---

## Installation and Usage

### Prerequisites
```bash
# Ensure mamba is available (preferred over conda)
command -v mamba || echo "Install mamba for best performance"

# Activate environment
mamba activate ./env
```

### Starting the Server
```bash
# Development mode
fastmcp dev src/server.py

# Production mode (with Claude Desktop)
# Add to Claude config:
{
  "mcpServers": {
    "DNABERT": {
      "command": "mamba",
      "args": ["run", "-p", "./env", "python", "src/server.py"]
    }
  }
}
```

### Testing
```bash
# Test server functions
python tests/test_server_functions.py

# Test basic MCP functionality
python tests/test_mcp_basic.py
```

---

## Development Notes

### Code Structure
```
src/
├── server.py              # Main MCP server with tool definitions
├── tools/                 # Future: separate tool modules
├── jobs/
│   ├── manager.py          # Job queue and persistence
│   └── store.py            # Future: database backend
└── utils.py                # Future: shared utilities
```

### Adding New Tools

1. **Sync Tool Pattern**:
```python
@mcp.tool()
def new_sync_tool(input_file: str, param: str = "default") -> dict:
    try:
        # Import script function
        from script_name import main_function

        # Validate inputs
        if not Path(input_file).exists():
            return {"status": "error", "error": "File not found"}

        # Execute
        result = main_function(input_file, param=param)

        # Return structured response
        return {"status": "success", **result}
    except Exception as e:
        return {"status": "error", "error": str(e)}
```

2. **Submit Tool Pattern**:
```python
@mcp.tool()
def submit_new_tool(input_file: str, job_name: str = None) -> dict:
    script_path = str(SCRIPTS_DIR / "script_name.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={"input": input_file, "param": param},
        job_name=job_name
    )
```

### Future Enhancements
1. **Additional Use Cases**: More DNABERT scripts from Step 5
2. **Database Backend**: PostgreSQL/SQLite for job persistence
3. **Web UI**: FastAPI frontend for job monitoring
4. **Metrics**: Performance monitoring and logging
5. **Caching**: Model loading optimization
6. **Streaming**: Large file processing support

---

## Success Criteria Met ✅

- [x] MCP server created at `src/server.py`
- [x] Job manager implemented for async operations
- [x] Sync tools created for fast operations (<10 min)
- [x] Submit tools created for long-running operations (>10 min)
- [x] Batch processing support for applicable tools
- [x] Job management tools working (status, result, log, cancel, list)
- [x] All tools have clear descriptions for LLM use
- [x] Error handling returns structured responses
- [x] Server starts without errors: `fastmcp dev src/server.py`
- [x] Tool functions tested and working
- [x] Documentation created in `reports/step6_mcp_tools.md`

## Tool Classification Summary

| Script | API Type | Reason | MCP Tools Created |
|--------|----------|--------|------------------|
| `dna_sequence_embedding.py` | Sync + Submit | ~2 min for 1K sequences | `extract_dna_embeddings`, `submit_dna_embeddings` |
| `dna_embedding_v2.py` | Sync + Submit | ~2 min for 1K sequences, enhanced features | `extract_dna_embeddings_v2`, `submit_dna_embeddings_v2` |
| Batch processing | Submit only | Multiple files, always >10 min | `submit_batch_dna_embeddings` |

**Total Tools**: 20

- 2 synchronous embedding tools
- 3 asynchronous embedding tools
- 5 job-management tools
- 10 explicitly unimplemented placeholder tools
