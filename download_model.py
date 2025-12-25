#!/usr/bin/env python3
"""
Download DNABERT model from HuggingFace or create a minimal working model for testing
"""
import os
import sys
import requests
import torch
sys.path.append("repo/DNABERT/src")

def download_file(url, local_path):
    """Download a file from URL to local path"""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()

        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

def create_minimal_model():
    """Create a minimal BERT model for testing purposes"""
    try:
        from transformers import BertConfig, BertModel

        # Use the same config as DNABERT-6
        config_path = "repo/DNABERT/src/transformers/dnabert-config/bert-config-6/config.json"
        config = BertConfig.from_pretrained(config_path)

        # Create model with random weights
        model = BertModel(config)

        # Save to examples/models/dnabert-6-test
        model_dir = "examples/models/dnabert-6-test"
        os.makedirs(model_dir, exist_ok=True)
        model.save_pretrained(model_dir)

        # Also copy the tokenizer files
        tokenizer_dir = "repo/DNABERT/src/transformers/dnabert-config/bert-config-6/"
        import shutil
        for file in ["vocab.txt", "config.json", "special_tokens_map.json", "tokenizer_config.json"]:
            src = os.path.join(tokenizer_dir, file)
            dst = os.path.join(model_dir, file)
            if os.path.exists(src):
                shutil.copy2(src, dst)

        print(f"✅ Created minimal test model at {model_dir}")
        return model_dir

    except Exception as e:
        print(f"❌ Failed to create minimal model: {e}")
        return None

def try_download_real_model():
    """Attempt to download the real DNABERT-6 model"""

    # Try direct download from HuggingFace files
    base_url = "https://huggingface.co/zhihan1996/DNA_bert_6/resolve/main/"
    files_to_download = [
        "config.json",
        "pytorch_model.bin",
        "vocab.txt",
        "special_tokens_map.json",
        "tokenizer_config.json"
    ]

    model_dir = "examples/models/dnabert-6-real"

    success = True
    for file in files_to_download:
        url = base_url + file
        local_path = os.path.join(model_dir, file)
        print(f"Downloading {file}...")
        if not download_file(url, local_path):
            success = False
            break

    if success:
        print(f"✅ Downloaded real DNABERT-6 model to {model_dir}")
        return model_dir
    else:
        print("❌ Failed to download real model")
        return None

if __name__ == "__main__":
    print("Attempting to get DNABERT model...")

    # First try to download the real model
    real_model_path = try_download_real_model()

    if real_model_path:
        print(f"Success! Use --model_path {real_model_path}")
    else:
        print("Real model download failed. Creating test model...")
        test_model_path = create_minimal_model()

        if test_model_path:
            print(f"Test model created! Use --model_path {test_model_path}")
            print("⚠️  Note: This is a test model with random weights, not pre-trained.")
        else:
            print("❌ Failed to create any usable model")
            sys.exit(1)