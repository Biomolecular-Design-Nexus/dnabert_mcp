# Step 3: Use Cases Report

## Scan Information
- **Scan Date**: 2024-12-24
- **Filter Applied**: DNA sequence embedding, promoter prediction, splice site prediction, DNA sequence classification, fine-tuning for genomic tasks
- **Python Version**: 3.6 (legacy), 3.10 (main)
- **Environment Strategy**: dual

## Use Cases

### UC-001: Fine-tune for Promoter Prediction
- **Description**: Fine-tune a pre-trained DNABERT model for DNA promoter sequence classification
- **Script Path**: `examples/use_case_1_finetune_promoter.py`
- **Complexity**: medium
- **Priority**: high
- **Environment**: `./env_py36`
- **Source**: `repo/DNABERT/README.md` section 3.3, `repo/DNABERT/examples/run_finetune.py`

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| model_path | path | Pre-trained DNABERT model directory | --model_path |
| data_dir | path | Training data directory (train.tsv, dev.tsv) | --data_dir |
| kmer | int | K-mer size (3,4,5,6) | --kmer |
| output_dir | path | Output directory for fine-tuned model | --output_dir |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| fine_tuned_model | directory | Fine-tuned DNABERT model |
| training_logs | files | Training loss and metrics logs |

**Example Usage:**
```bash
mamba run -p ./env_py36 python examples/use_case_1_finetune_promoter.py \
    --model_path /path/to/pretrained/dnabert-6 \
    --data_dir examples/data/ft/6 \
    --output_dir ./fine_tuned_model \
    --num_train_epochs 5
```

**Example Data**: `examples/data/ft/6/train.tsv`, `examples/data/ft/6/dev.tsv`

---

### UC-002: DNA Sequence Prediction/Classification
- **Description**: Use fine-tuned DNABERT model to predict/classify DNA sequences
- **Script Path**: `examples/use_case_2_predict_sequences.py`
- **Complexity**: simple
- **Priority**: high
- **Environment**: `./env_py36`
- **Source**: `repo/DNABERT/README.md` section 4, `repo/DNABERT/examples/run_finetune.py`

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| model_path | path | Fine-tuned DNABERT model directory | --model_path |
| data_dir | path | Test data directory (dev.tsv) | --data_dir |
| output_dir | path | Output directory for predictions | --output_dir |
| batch_size | int | Prediction batch size | --per_gpu_pred_batch_size |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| predictions | npy | Raw prediction scores |
| detailed_results | csv | Sequences with predictions and probabilities |

**Example Usage:**
```bash
mamba run -p ./env_py36 python examples/use_case_2_predict_sequences.py \
    --model_path ./fine_tuned_model \
    --data_dir examples/data/ft/6 \
    --output_dir ./predictions
```

**Example Data**: `examples/data/ft/6/dev.tsv`

---

### UC-003: Attention Visualization
- **Description**: Generate attention heatmaps to understand which parts of DNA sequences the model focuses on
- **Script Path**: `examples/use_case_3_attention_visualization.py`
- **Complexity**: medium
- **Priority**: medium
- **Environment**: `./env_py36`
- **Source**: `repo/DNABERT/README.md` section 5.1, visualization workflow

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| model_path | path | Fine-tuned DNABERT model directory | --model_path |
| data_dir | path | Sequence data for visualization | --data_dir |
| output_dir | path | Output directory for attention files | --output_dir |
| max_seq_length | int | Maximum sequence length | --max_seq_length |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| attention_scores | npy | Attention weight matrices |
| visualization_summary | txt | Summary of visualization results |

**Example Usage:**
```bash
mamba run -p ./env_py36 python examples/use_case_3_attention_visualization.py \
    --model_path ./fine_tuned_model \
    --data_dir examples/data/ft/6 \
    --output_dir ./visualizations
```

**Example Data**: `examples/data/ft/6/dev.tsv`

---

### UC-004: Motif Discovery and Analysis
- **Description**: Discover important DNA sequence motifs using DNABERT attention scores
- **Script Path**: `examples/use_case_4_motif_analysis.py`
- **Complexity**: complex
- **Priority**: high
- **Environment**: `./env_py36`
- **Source**: `repo/DNABERT/README.md` section 6, `repo/DNABERT/motif/find_motifs.py`

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| data_dir | path | Original sequence data directory | --data_dir |
| predict_dir | path | Attention scores directory | --predict_dir |
| output_dir | path | Output directory for motifs | --output_dir |
| window_size | int | Motif scanning window size | --window_size |
| pval_cutoff | float | P-value cutoff for significance | --pval_cutoff |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| motif_files | txt | Individual motif sequence files |
| weblogo_images | png | Sequence logo visualizations |
| motif_summary | txt | Analysis summary report |

**Example Usage:**
```bash
mamba run -p ./env_py36 python examples/use_case_4_motif_analysis.py \
    --data_dir examples/data/ft/6 \
    --predict_dir ./visualizations \
    --output_dir ./motifs \
    --window_size 24 \
    --min_len 5
```

**Example Data**: Requires attention scores from UC-003

---

### UC-005: Genomic Variants Analysis (SNPs)
- **Description**: Analyze the effect of genomic variants (SNPs, insertions, deletions) on DNA sequence predictions
- **Script Path**: `examples/use_case_5_genomic_variants.py`
- **Complexity**: complex
- **Priority**: medium
- **Environment**: `./env_py36`
- **Source**: `repo/DNABERT/README.md` section 7, `repo/DNABERT/SNP/` scripts

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| model_path | path | Fine-tuned DNABERT model directory | --model_path |
| data_file | path | Original sequence file | --data_file |
| mut_file | path | Mutation specification file (optional) | --mut_file |
| output_dir | path | Output directory for variant analysis | --output_dir |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| mutations_analysis | tsv | Variant effects with scores and statistics |
| mutated_sequences | tsv | Generated mutated sequences |
| prediction_differences | npy | Prediction score differences |

**Example Usage:**
```bash
mamba run -p ./env_py36 python examples/use_case_5_genomic_variants.py \
    --model_path ./fine_tuned_model \
    --data_file examples/data/ft/6/dev.tsv \
    --output_dir ./variants
```

**Example Data**: `examples/data/ft/6/dev.tsv`

---

### UC-006: DNA Sequence Embedding Extraction
- **Description**: Extract high-dimensional feature representations (embeddings) from DNA sequences for downstream machine learning
- **Script Path**: `examples/use_case_6_sequence_embedding.py`
- **Complexity**: medium
- **Priority**: high
- **Environment**: `./env_py36`
- **Source**: Transformer model internal representations, custom implementation

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| model_path | path | DNABERT model directory | --model_path |
| data_file | path | DNA sequence file | --data_file |
| output_dir | path | Output directory for embeddings | --output_dir |
| layer | int | Model layer for extraction | --layer |
| pooling | str | Pooling strategy (cls, mean, max) | --pooling |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| embeddings | npy | Sequence embeddings matrix |
| attention_weights | npy | Attention weight matrices |
| embeddings_pca | npy | PCA-reduced embeddings |
| visualization | png | t-SNE visualization plot |

**Example Usage:**
```bash
mamba run -p ./env_py36 python examples/use_case_6_sequence_embedding.py \
    --model_path ./fine_tuned_model \
    --data_file examples/data/ft/6/dev.tsv \
    --output_dir ./embeddings \
    --pooling cls
```

**Example Data**: `examples/data/ft/6/dev.tsv`

---

## Summary

| Metric | Count |
|--------|-------|
| Total Found | 6 |
| Scripts Created | 6 |
| High Priority | 4 |
| Medium Priority | 2 |
| Low Priority | 0 |
| Demo Data Copied | ✅ |

## Demo Data Index

| Source | Destination | Description |
|--------|-------------|-------------|
| `repo/DNABERT/examples/sample_data/ft/6/train.tsv` | `examples/data/ft/6/train.tsv` | Training data for promoter prediction (~500k sequences, 21MB) |
| `repo/DNABERT/examples/sample_data/ft/6/dev.tsv` | `examples/data/ft/6/dev.tsv` | Development/test data (~15k sequences, 675KB) |
| `repo/DNABERT/examples/sample_data/pre/6_3k.txt` | `examples/data/pre/6_3k.txt` | Sample pre-training data in k-mer format (5.2MB) |

## Implementation Notes

### Filter Compliance
All identified use cases align with the specified filter criteria:
- ✅ DNA sequence embedding (UC-006)
- ✅ Promoter prediction (UC-001, UC-002)
- ✅ DNA sequence classification (UC-002)
- ✅ Fine-tuning for genomic tasks (UC-001)
- ✅ Splice site prediction capabilities (through UC-001 fine-tuning approach)

### Script Features
- **Error Handling**: All scripts include comprehensive error checking and validation
- **Logging**: Detailed logging for debugging and monitoring
- **Flexible Parameters**: Command-line arguments for customization
- **Output Analysis**: Built-in analysis and summary generation
- **Documentation**: Inline comments and usage examples

### Environment Requirements
- All scripts require `./env_py36` (Python 3.6) for DNABERT compatibility
- GPU support available but CPU fallback included
- Memory requirements scale with sequence length and batch size
- Batch processing optimized for efficiency

### Integration Potential
These use cases provide excellent foundation for MCP tools:
1. **High Priority** use cases suitable for primary MCP tool functions
2. **Medium Priority** use cases for advanced analysis features
3. **Modular Design** allows combining use cases for complex workflows
4. **Standardized I/O** makes integration with MCP server straightforward