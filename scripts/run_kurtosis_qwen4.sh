#!/bin/bash
# Key-Kurtosis von Qwen3.8-27B und Qwen4-35B-A3B nach dem Protokoll der Arbeit:
# WikiText-2, erste 4096 Tokens, Seed 42, Hauptstichprobe (test) und zweite
# Kalibrationsstichprobe (validation), mit --per-head und --tail wie kv_distributions_v2.
#
# Abweichungen von der Arbeit, im JSON vermerkt:
#   - Gewichte FP8 (Qwen-Veroeffentlichung, 128er-Bloecke) statt FP16: BF16 passt mit
#     56 bzw. 114 GB weder in 32 GB VRAM noch mit Auslagerung in 70 GB RAM.
#   - Rechnen in bfloat16 statt float16 (beide Modelle sind BF16-nativ).
#   - Teilweise Auslagerung in den RAM (--device auto); aendert nur den Ort, nicht die Werte.
#   - Nur die Layer mit KV-Cache (Hybride: 16 von 64 bzw. 10 von 40).
#
# Aufruf in WSL:  HF_DIR=~/ai-models/hf PY=~/.venvs/kvq/bin/python scripts/run_kurtosis_qwen4.sh
set -u
cd "$(dirname "$0")"
HF_DIR=${HF_DIR:-$HOME/ai-models/hf}
PY=${PY:-python}
GPU_GIB=${GPU_GIB:-22}
OUT=../results/qwen4_probe/kv_distributions
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in Qwen3.8-27B-FP8 Qwen4-35B-A3B-FP8; do
  for split in test validation; do
    echo "=== $(date +%H:%M:%S) $m $split"
    "$PY" analyze_kv_distributions.py --model "$HF_DIR/$m" --max-tokens 4096 --seed 42 \
      --dtype bfloat16 --device auto --max-memory-gpu "$GPU_GIB" --split "$split" \
      --per-head --tail --output-dir "$OUT" 2>&1 | grep -vE "Warning|warn\(|falling back"
  done
done
echo "=== $(date +%H:%M:%S) fertig"
