# DNABERT Use Cases and Examples

This directory contains standalone Python scripts demonstrating various use cases of DNABERT for DNA sequence analysis.

## Available Use Cases

| Script | Use Case | Description | Priority | Environment |
|--------|----------|-------------|----------|-------------|
| `use_case_1_finetune_promoter.py` | Fine-tuning for Promoter Prediction | Fine-tune DNABERT for DNA promoter classification tasks | High | env_py36 |
| `use_case_2_predict_sequences.py` | DNA Sequence Prediction | Use fine-tuned model for sequence classification | High | env_py36 |
| `use_case_3_attention_visualization.py` | Attention Visualization | Generate attention heatmaps to understand model focus | Medium | env_py36 |
| `use_case_4_motif_analysis.py` | Motif Discovery | Discover DNA motifs using attention scores | High | env_py36 |
| `use_case_5_genomic_variants.py` | Genomic Variants Analysis | Analyze effect of SNPs/mutations on predictions | Medium | env_py36 |
| `use_case_6_sequence_embedding.py` | DNA Sequence Embedding | Extract sequence embeddings for downstream analysis | High | env_py36 |

## Demo Data

The `data/` directory contains sample datasets for testing:

### Fine-tuning Data (`data/ft/6/`)
- `train.tsv` - Training data for promoter prediction (21MB, 32,366 sequences)
- `dev.tsv` - Development/test data for evaluation (660KB, 1,000 sequences)

### Pre-training Data (`data/pre/`)
- `6_3k.txt` - Sample pre-training data with k-mer=6 format (5.2MB)

## Usage Examples

### 1. Fine-tune for Promoter Prediction

First, download a pre-trained DNABERT model, then:

```bash
# Activate DNABERT environment
mamba activate ./env_py36

# Fine-tune DNABERT-6 for promoter prediction
python examples/use_case_1_finetune_promoter.py \
    --model_path /path/to/pretrained/dnabert-6 \
    --data_dir examples/data/ft/6 \
    --output_dir ./fine_tuned_model \
    --num_train_epochs 3  # Must be a whole number >= 1
```

### 2. Make Predictions

```bash
# Predict sequences using fine-tuned model
python examples/use_case_2_predict_sequences.py \
    --model_path ./fine_tuned_model \
    --data_dir examples/data/ft/6 \
    --output_dir ./predictions
```

### 3. Visualize Attention

```bash
# Generate attention visualizations
python examples/use_case_3_attention_visualization.py \
    --model_path ./fine_tuned_model \
    --data_dir examples/data/ft/6 \
    --output_dir ./visualizations
```

### 4. Discover Motifs

```bash
# Analyze motifs from attention scores
python examples/use_case_4_motif_analysis.py \
    --data_dir examples/data/ft/6 \
    --predict_dir ./visualizations \
    --output_dir ./motifs
```

### 5. Analyze Genomic Variants

```bash
# Analyze effect of mutations
python examples/use_case_5_genomic_variants.py \
    --model_path ./fine_tuned_model \
    --data_file examples/data/ft/6/dev.tsv \
    --output_dir ./variants
```

### 6. Extract Sequence Embeddings

```bash
# Extract embeddings for downstream analysis
python examples/use_case_6_sequence_embedding.py \
    --model_path ./fine_tuned_model \
    --data_file examples/data/ft/6/dev.tsv \
    --output_dir ./embeddings \
    --pooling cls
```

## Pre-trained Models

DNABERT provides pre-trained models with different k-mer sizes:

- **DNABERT-3**: https://huggingface.co/zhihan1996/DNA_bert_3
- **DNABERT-4**: https://huggingface.co/zhihan1996/DNA_bert_4
- **DNABERT-5**: https://huggingface.co/zhihan1996/DNA_bert_5
- **DNABERT-6**: https://huggingface.co/zhihan1996/DNA_bert_6 (recommended)

Download and extract the model before running the scripts.

## Environment Requirements

All scripts require the `env_py36` environment with:
- Python 3.6
- PyTorch 1.7+
- DNABERT Transformers library
- BioPython
- NumPy, Pandas
- Scikit-learn (for embedding analysis)
- Statsmodels and pyahocorasick (for motif analysis)

The wrappers use the absolute interpreter path and the local model tokenizer;
they do not fetch the `dnaN` tokenizer shortcuts from the network.

## Data Format

### Training/Test Data Format (TSV)
```
sequence\tlabel
1\tATCGATCGATCG...
0\tGCTAGCTAGCTA...
```

### Mutation File Format
```
sequence_index\tstart_position\tend_position\tnew_base
0\t5\t6\tA
0\t10\t11\tT
```

## Output Formats

- **Predictions**: NumPy arrays (`.npy`) and CSV files
- **Attention**: NumPy arrays with shape `[batch, heads, seq_len, seq_len]`
- **Motifs**: Text files (`.txt`) and WebLogo images (`.png`)
- **Embeddings**: NumPy arrays with shape `[num_sequences, hidden_size]`
- **Variants**: TSV files with effect scores and statistics

## Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**: Add `--device cpu` to run on CPU
2. **Memory Issues**: Reduce `--batch_size` or `--per_gpu_*_batch_size`
3. **Environment Issues**: Ensure `mamba activate ./env_py36` is run first
4. **Model Not Found**: Download pre-trained models from HuggingFace
5. **Import Errors**: Check that DNABERT repo is in the correct path

### Environment Activation

```bash
# Always activate the DNABERT environment first
mamba activate ./env_py36

# Verify installation
python -c "import torch; import transformers; print('OK')"
```

### Memory Requirements

- **Fine-tuning**: 8GB+ GPU memory recommended
- **Prediction**: 4GB+ GPU memory
- **Embedding**: Scales with batch size and sequence length

## Further Reading

- [DNABERT Paper](https://academic.oup.com/bioinformatics/article/37/15/2112/6083554)
- [DNABERT-2](https://github.com/Zhihan1996/DNABERT_2) (Next generation)
- [HuggingFace Models](https://huggingface.co/zhihan1996)
