# DNABERT MCP

**DNA sequence embedding extraction with the pre-trained DNABERT-6 model via Docker**

An MCP (Model Context Protocol) server for [DNABERT](https://github.com/jerryji1993/DNABERT), a BERT model pre-trained on genomic DNA. The DNABERT-6 weights are baked into the image. Core capabilities:
- Extract 768-dimensional embeddings from k-mer tokenized DNA sequences
- Enhanced extraction with sequence validation and memory estimation
- Process large datasets and multiple files as background jobs
- Track long-running jobs with status, logs, and result retrieval

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/dnabert_mcp:latest
claude mcp add dnabert -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` ghcr.io/macromnex/dnabert_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/dnabert_mcp.git
cd dnabert_mcp
docker build -t dnabert_mcp:latest .
claude mcp add dnabert -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` dnabert_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.
The pre-trained DNABERT-6 model (Hugging Face `zhihan1996/DNA_bert_6`) is baked into the image at the default model path. Pass an `output_file` / `output_dir` under the mounted directory to keep results: job directories live inside the container and disappear with `--rm`.

**Requirements:**
- Docker with GPU support (`nvidia-docker` or Docker with NVIDIA runtime)
- Claude Code installed
- Git (for Approach 2, to clone the repository)

**About the Docker Flags:**
- `-i` — Interactive mode for Claude Code
- `--rm` — Automatically remove container after exit
- `` --user `id -u`:`id -g` `` — Runs the container as your current user, so output files are owned by you (not root)
- `--gpus all` — Grants access to all available GPUs
- `--ipc=host` — Uses host IPC namespace for better performance
- `-v` — Mounts your project directory so the container can access your data

---

## Verify Installation

After adding the MCP server, you can verify it's working:

```bash
# List registered MCP servers
claude mcp list

# You should see 'dnabert' in the output
```

In Claude Code, you can now use all 20 DNABERT tools (tools marked *placeholder* return a "not yet implemented" error):
- `extract_dna_embeddings` — Extract DNA sequence embeddings using DNABERT (fast operation for <1000 sequences)
- `extract_dna_embeddings_v2` — Extract DNA sequence embeddings using enhanced DNABERT script with shared library
- `submit_dna_embeddings` — Submit DNA embedding extraction for background processing (large datasets)
- `submit_dna_embeddings_v2` — Submit enhanced DNA embedding extraction for background processing
- `submit_batch_dna_embeddings` — Submit batch DNA embedding extraction for multiple sequence files
- `generate_dna_sequences` — Generate DNA sequences from prompts (*placeholder*)
- `predict_variant_effects` — Predict variant pathogenicity effects for small variant sets (*placeholder*)
- `score_sequences` — Score DNA sequences for quality assessment (*placeholder*)
- `submit_dna_generation` — Submit DNA sequence generation for background processing (*placeholder*)
- `submit_variant_effect_prediction` — Submit variant effect prediction for large variant sets (*placeholder*)
- `submit_sequence_embeddings` — Submit sequence embeddings extraction for background processing (*placeholder*)
- `submit_sequence_scoring` — Submit large-scale sequence scoring for background processing (*placeholder*)
- `submit_phage_genome_design` — Submit novel phage genome design for background processing (*placeholder*)
- `submit_batch_dna_generation` — Submit batch DNA generation for multiple prompt files (*placeholder*)
- `submit_batch_sequence_analysis` — Submit batch sequence analysis (scoring + embeddings) for multiple files (*placeholder*)
- `get_job_status` — Get the status of a submitted job
- `get_job_result` — Get the results of a completed job
- `get_job_log` — Get log output from a running or completed job
- `cancel_job` — Cancel a running job
- `list_jobs` — List all submitted jobs

---

## Next Steps

- **Detailed documentation**: See [detail.md](detail.md) for comprehensive guides on:
  - Local conda environment setup (alternative to Docker)
  - Standalone embedding scripts (basic and enhanced versions)
  - MCP server installation options and Gemini CLI configuration
  - Available tools and their parameters
  - Example workflows, demo data format, and the embedding configuration file
  - Troubleshooting and development

---

## Usage Examples

Once registered, you can use the DNABERT tools directly in Claude Code. Here are some common workflows:

### Example 1: Embedding Extraction

```
I have k-mer tokenized DNA sequences in /path/to/sequences.tsv (a 'sequence' column of space-separated 6-mers). Can you extract DNABERT embeddings using extract_dna_embeddings and report the embedding shape and summary statistics?
```

### Example 2: Embeddings Saved for Downstream Analysis

```
Use extract_dna_embeddings on /path/to/promoters.tsv with batch_size 16 on the GPU, and save the results to /path/to/results/promoter_embeddings/ so I can train a classifier on them later.
```

### Example 3: Large Dataset in the Background

```
I have about 30,000 sequences in /path/to/train.tsv. Can you submit them for embedding extraction using submit_dna_embeddings with output_dir /path/to/results/embeddings/, and track the job with get_job_status until it completes?
```

---

## Troubleshooting

**Docker not found?**
```bash
docker --version  # Install Docker if missing
```

**GPU not accessible?**
- Ensure NVIDIA Docker runtime is installed
- Check with `docker run --gpus all ubuntu nvidia-smi`

**Claude Code not found?**
```bash
# Install Claude Code
npm install -g @anthropic-ai/claude-code
```

**Job results disappear after the session?**
- Background jobs write inside the container unless an output path is given, so results are lost when the `--rm` container exits. Pass `output_file` / `output_dir` under your mounted project directory.

**Invalid input file format?**
- Input must be a TSV with a `sequence` column containing space-separated k-mer tokens (k=6 by default), e.g. `GTGGGG TGGGGA GGGGAG ...`.

**A tool returns "not yet implemented"?**
- Only the embedding tools are functional; generation, variant-effect, and scoring tools are placeholders.

---

## License

Based on [DNABERT](https://github.com/jerryji1993/DNABERT) — Apache 2.0
