#!/bin/bash
# Key-Kurtosis von Qwen3.8-27B und Qwen4-35B-A3B nach dem Protokoll der Arbeit:
# WikiText-2, erste 4096 Tokens, Seed 42, Hauptstichprobe (test) und zweite
# Kalibrationsstichprobe (validation), mit --per-head und --tail wie kv_distributions_v2.
#
# Abweichungen von der Arbeit, im JSON vermerkt:
#   - Gewichte FP8 (Qwen-Veroeffentlichung, 128er-Bloecke) statt FP16: BF16 passt mit
#     56 bzw. 114 GB weder in 32 GB VRAM noch mit Auslagerung in 70 GB RAM.
#   - Rechnen in bfloat16 statt float16 (beide Modelle sind BF16-nativ).
#   - Teilweise Auslagerung in den RAM; aendert nur den Ort, nicht die Werte.
#     Qwen3.8: --device auto mit GPU-Grenze. Qwen4: nur die MoE-Experten (30,8 GiB FP8)
#     in den RAM, Engram-Tabelle (19,1 GiB), DeltaNet und Attention fest auf der GPU.
#     Schichtweises Auslagern (--device auto) scheitert bei Qwen4: das Gated DeltaNet
#     liest conv1d.weight direkt und bekommt einen Meta-Tensor (04.12.2026).
#   - Nur die Layer mit KV-Cache (Hybride: 16 von 64 bzw. 10 von 40).
#
# Aufruf in WSL:  HF_DIR=~/ai-models/hf PY=~/.venvs/kvq/bin/python scripts/run_kurtosis_qwen4.sh
# Nur ein Modell: MODELS=Qwen4-35B-A3B-FP8 scripts/run_kurtosis_qwen4.sh
# Die FP8-Ordner liegen seit 23.12.2026 nicht mehr unter HF_DIR, sondern im NAS-Archiv
# (software/AI/llm); vor einem neuen Lauf zurueckholen: ai-stack docs/MODELL_ARCHIV_NAS.md.
set -u
cd "$(dirname "$0")"
HF_DIR=${HF_DIR:-$HOME/ai-models/hf}
PY=${PY:-python}
GPU_GIB=${GPU_GIB:-22}
MODELS=${MODELS:-Qwen3.8-27B-FP8 Qwen4-35B-A3B-FP8}
OUT=../results/qwen4_probe/kv_distributions
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in $MODELS; do
  case $m in
    Qwen4-*) place=(--offload-modules '\.mlp\.experts$') ;;
    *)       place=(--device auto --max-memory-gpu "$GPU_GIB") ;;
  esac
  for split in test validation; do
    echo "=== $(date +%H:%M:%S) $m $split"
    "$PY" analyze_kv_distributions.py --model "$HF_DIR/$m" --max-tokens 4096 --seed 42 \
      --dtype bfloat16 "${place[@]}" --split "$split" \
      --per-head --tail --output-dir "$OUT" 2>&1 | grep -vE "Warning|warn\(|falling back"
  done
done
echo "=== $(date +%H:%M:%S) fertig"
