#!/usr/bin/env python3
"""
Test script to validate DNABERT environment and dependencies
"""
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ.get("DNABERT_REPO_ROOT", PROJECT_ROOT / "repo/DNABERT"))
sys.path.append(str(REPO_ROOT / "src"))

def test_imports():
    """Test if all required imports work"""
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__} - Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False

    try:
        import pandas as pd
        print(f"✅ Pandas {pd.__version__}")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False

    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False

    try:
        from transformers import BertTokenizer, BertModel, BertConfig
        print("✅ Transformers library imported successfully")
    except ImportError as e:
        print(f"❌ Transformers import failed: {e}")
        return False

    return True

def test_tokenizer():
    """Test if tokenizer can be loaded"""
    try:
        from transformers import BertTokenizer
        tokenizer_path = REPO_ROOT / "src/transformers/dnabert-config/bert-config-6"
        tokenizer = BertTokenizer.from_pretrained(str(tokenizer_path), do_lower_case=False)
        print(f"✅ Tokenizer loaded successfully - Vocab size: {tokenizer.vocab_size}")

        # Test tokenization
        test_kmers = "AAAAAA AAAAAT AAATTT AATTTG ATTTGA"
        tokens = tokenizer.tokenize(test_kmers)
        print(f"✅ Test tokenization: {test_kmers[:20]}... -> {len(tokens)} tokens")
        return True
    except Exception as e:
        print(f"❌ Tokenizer test failed: {e}")
        return False

def test_data_loading():
    """Test if data can be loaded"""
    try:
        import pandas as pd
        data_file = PROJECT_ROOT / "examples/data/ft/6/dev.tsv"
        data = pd.read_csv(data_file, sep='\t')
        print(f"✅ Data loaded: {len(data)} sequences")
        print(f"   Columns: {list(data.columns)}")
        print(f"   Sample sequence length: {len(data['sequence'].iloc[0])}")
        return True
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

if __name__ == "__main__":
    print("DNABERT Environment Test")
    print("=" * 40)

    all_good = True
    all_good &= test_imports()
    print()
    all_good &= test_tokenizer()
    print()
    all_good &= test_data_loading()
    print()

    if all_good:
        print("🎉 All tests passed! Environment is ready.")
        sys.exit(0)
    else:
        print("💥 Some tests failed. Check the output above.")
        sys.exit(1)
