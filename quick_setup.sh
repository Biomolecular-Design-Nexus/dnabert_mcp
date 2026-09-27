#!/bin/bash
# Quick setup script for DNABERT MCP
# DNA sequence analysis using original DNABERT

set -e
cd "$(dirname "$0")"

echo "Setting up DNABERT MCP..."

# Create main conda/mamba environment with Python 3.10
(command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 -y) || \
(command -v conda >/dev/null 2>&1 && conda create -p ./env python=3.10 -y) || \
(echo "Warning: Neither mamba nor conda found, creating venv instead" && python3 -m venv ./env)

# Create Python 3.6 environment for DNABERT (requires mamba/conda)
(command -v mamba >/dev/null 2>&1 && mamba create -p ./env_py36 python=3.6 -y) || \
(command -v conda >/dev/null 2>&1 && conda create -p ./env_py36 python=3.6 -y) || \
(echo "Warning: Neither mamba nor conda found, skipping Python 3.6 environment" && exit 1)

# Install main environment dependencies
./env/bin/pip install fastmcp==2.14.1 loguru==0.7.3 pandas==2.3.3 numpy==2.2.6 tqdm==4.67.1

# Install Python 3.6 environment dependencies
./env_py36/bin/pip install torch==1.7.1 torchvision==0.8.2 transformers==2.5.0 numpy==1.19.5 pandas==1.1.5
./env_py36/bin/pip install biopython==1.79 scikit-learn==0.24.2 scipy==1.5.4 tensorboard==2.9.0

# Install DNABERT package
if [ -d repo/DNABERT ]; then
    cd repo/DNABERT && ../env_py36/bin/pip install --editable . && cd ../..
fi

# Ensure fastmcp is installed
./env/bin/pip install --ignore-installed fastmcp

echo "Setup complete for DNABERT MCP!"
echo "To activate main env: conda activate ./env"
echo "To activate DNABERT env: conda activate ./env_py36"
