FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env): MCP server + DNABERT stack. Sync tools import the model
# in-process; the job manager runs scripts with `mamba run -p ./env_py36`, so
# /app/env_py36 is a symlink to the same prefix.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
# Deps of the DNABERT-bundled transformers 2.5 fork (repo/DNABERT/src/transformers, put first
# on sys.path by the scripts). tokenizers 0.5.0 has no py3.10 wheel; 0.13 keeps the used API.
RUN /app/env/bin/pip install --no-cache-dir \
      "numpy<2" pandas scikit-learn tokenizers==0.13.3 sentencepiece sacremoses regex \
      boto3 filelock requests tqdm fastmcp==2.14.1 "mcp<2" loguru \
    && ln -s /app/env /app/env_py36

# DNABERT source, pinned commit
ARG DNABERT_COMMIT=b6da04ec9a7d4e53efe5b33a6ce1a21c0e7ac413
RUN for i in 1 2 3; do git clone https://github.com/jerryji1993/DNABERT /app/repo/DNABERT && break || (rm -rf /app/repo/DNABERT; sleep 5); done \
    && git -C /app/repo/DNABERT checkout ${DNABERT_COMMIT} \
    && rm -rf /app/repo/DNABERT/.git

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

# Bake pre-trained DNABERT-6 (HF zhihan1996/DNA_bert_6) at the default model path
ARG HF=https://huggingface.co/zhihan1996/DNA_bert_6/resolve/main
RUN mkdir -p /app/examples/models/dnabert-6-real && cd /app/examples/models/dnabert-6-real \
    && for f in config.json pytorch_model.bin vocab.txt special_tokens_map.json tokenizer_config.json; do \
         wget -q --tries=3 -O $f ${HF}/$f || exit 1; done \
    && printf '%s\n' \
      "4263c6ae1df85a5d119bad7636a0a7701c17ad2bdd110a3bbbc801a5c5e6bd88  config.json" \
      "e1688c3a3f881daff02a42b487e04612c4ec9ef33f1f02fa5f4e67d7b9865ca9  pytorch_model.bin" \
      "d8f61c247fc10f9b8c7f6baf4d31876f30076d4aaf9f31ff47b9e68badd62e61  vocab.txt" \
      "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3  special_tokens_map.json" \
      "ec70da9a619641c3b56e62cb949b8a07f2fdafdb8389b2c72649fb235a5580b3  tokenizer_config.json" \
       | sha256sum -c -

RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
