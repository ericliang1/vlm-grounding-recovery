FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    git make texlive-latex-base texlive-latex-extra texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# torch is provided by the base image at the pinned version
RUN grep -v '^torch==' requirements.txt > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app

# `make run` mounts the run store (images, VQAv2/POPE files, HF cache, outputs) at /store
ENV PYTHONPATH=/app:/app/experiments/qwen \
    PYT=python \
    GCQ_STORE=/store \
    GCQ_DATA=/store/data \
    GCQ_RUNS=/store/runs \
    HF_HOME=/store/hf_cache \
    TOKENIZERS_PARALLELISM=false
