#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source "${VENV:-$HOME/.venvs/global}/bin/activate"
export CUDA_HOME=/usr/local/cuda-12.8
python3 scripts/experiment_kv_split.py "$@"
